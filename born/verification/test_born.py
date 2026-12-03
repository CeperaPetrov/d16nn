"""Run with python -B verification/test_born.py; CPU and optional CUDA smoke coverage."""
import math
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from d16_complex import D16ComplexTensor as D
from d16_model import D16QwenConfig, D16QwenForCausalLM, encode_token_ids
from d16_qwen_distill import distillation_kl, _distillation_kl_from_topk


class BornTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_two_readouts_share_one_object(self):
        z = D.from_real(torch.tensor([[2., 1., 0.]]))
        torch.testing.assert_close(z.wedge_born().x, torch.tensor([[.8, .2, 0.]]))
        torch.testing.assert_close(z.wedge_softmax().x, torch.tensor([[2., 1., 0.]]).softmax(-1))
        torch.testing.assert_close(z.sampling_probabilities().x, z.wedge_softmax().x)
        torch.testing.assert_close(z.born_sampling_probabilities().x, z.wedge_born().x)
        for t in (0.25, 1., 2., 4.):
            expected = torch.tensor([[2., 1., 0.]]).pow(2/t)
            expected /= expected.sum(-1, keepdim=True)
            for op in range(16):
                torch.testing.assert_close(z.apply_group_op(op).born_sampling_probabilities(t).x, expected)
        for t in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                z.born_log_probabilities(t)

    def test_thresholds_masks_and_empty_support(self):
        z = D.from_real(torch.tensor([[2., 1., 0.], [0., 0., 0.]], dtype=torch.float64))
        for threshold in (-3., -1., 0., 1., 2.):
            p = z.wedge_born(eps=threshold)
            pt = z.wedge_born(eps=torch.tensor(threshold))
            torch.testing.assert_close(p.x, pt.x)
            self.assertTrue(torch.equal(p.rotation, pt.rotation))
        self.assertTrue(torch.equal(z.wedge_born(eps=-1).x, z.wedge_born().x))
        mixed = z.wedge_born(eps=torch.tensor([[-1., 1., 0.]]))
        torch.testing.assert_close(mixed.x[0], torch.tensor([1., 0., 0.], dtype=z.dtype))
        torch.testing.assert_close(z.wedge_born(eps="auto", rel=1.).x, mixed.x)
        self.assertTrue(z.wedge_born().is_zero()[1].all())
        allowed = torch.tensor([[True, False, True], [False, True, True]])
        u = z.wedge_born(allowed, zero_policy="uniform")
        torch.testing.assert_close(u.x[1], torch.tensor([0., .5, .5], dtype=z.dtype))
        self.assertTrue(z.wedge_born(torch.zeros_like(allowed), zero_policy="uniform").is_zero().all())
        zz = D.from_real(torch.tensor([[2., math.nan, 0.]]))
        self.assertTrue(zz.wedge_born().is_nan().all())
        self.assertFalse(zz.wedge_born(allowed[:1]).is_nan().any())
        with self.assertRaises(ValueError):
            z.born_sampling_probabilities()
        with self.assertRaises(ValueError):
            zz.born_argmax()
        self.assertTrue(z[0:1].born_cross_entropy(torch.tensor([2])).is_nan())
        self.assertTrue(torch.isposinf(z[0:1].born_sampling_nll(torch.tensor([2]))))

    def test_extreme_amplitudes_and_ignored_labels(self):
        z = D.from_real(torch.tensor([[1e-200, 1e200], [math.nan, 0.]], dtype=torch.float64))
        t = torch.tensor([0, -100])
        torch.testing.assert_close(z.born_sampling_nll(t), torch.tensor(800*math.log(10), dtype=torch.float64))
        torch.testing.assert_close(z.born_cross_entropy(t).x, z.born_sampling_nll(t))
        self.assertTrue(z.born_cross_entropy(torch.tensor([-100, -100])).is_nan())
        for s in (1e-150, 1e150):
            v = D.from_real(torch.tensor([[s, 2*s]], dtype=torch.float64))
            torch.testing.assert_close(v.wedge_born().x, torch.tensor([[.2,.8]], dtype=torch.float64))

    def test_gradients_and_masked_zeros(self):
        x = torch.tensor([[1.1, 2.3], [0.8, 0.6]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[.15, .12], [.08, .20]], dtype=torch.float64, requires_grad=True)
        targets = torch.tensor([0, 1])
        def loss(a,b):
            return D.pack(a,b).born_cross_entropy(targets).x
        self.assertTrue(torch.autograd.gradcheck(loss, (x, y)))
        power = x.square() + y.square()
        oracle = -(power / power.sum(-1, keepdim=True)).log().gather(-1, targets[:,None]).mean()
        torch.testing.assert_close(loss(x,y), oracle)
        for g, ref in zip(torch.autograd.grad(loss(x,y),(x,y)), torch.autograd.grad(oracle,(x,y))):
            torch.testing.assert_close(g, ref)
        z = D.pack(x,y)
        gate = z.wedge_born(torch.tensor([[False, False],[True, True]]))
        dx, dy = torch.autograd.grad(gate.x[:,0].sum(), (x,y))
        for grad in (dx,dy):
            self.assertTrue(grad.isfinite().all() and (grad[0] == 0).all())

    def test_full_and_topk_kl(self):
        amplitudes = torch.tensor([[1., 2., .7, .4]], dtype=torch.float64, requires_grad=True)
        teacher = torch.tensor([[-1., 2., -4., .1]], dtype=torch.float64)
        student = D.from_real(amplitudes)
        t = 2.
        logs = (amplitudes.pow(2/t) / amplitudes.pow(2/t).sum(-1,keepdim=True)).log()
        for k in (0, 2, 4):
            scores, idx = (teacher/t).topk(k or teacher.size(-1))
            qlog = scores.log_softmax(-1)
            ref = (qlog.exp()*(qlog - logs.gather(-1,idx))).sum(-1).mean()
            actual = distillation_kl(student, teacher, t, top_k=k).x
            compact = _distillation_kl_from_topk(student, idx, qlog.exp(), qlog, t).x
            torch.testing.assert_close(actual, ref)
            torch.testing.assert_close(compact, ref)
            torch.testing.assert_close(torch.autograd.grad(actual, amplitudes, retain_graph=True)[0],
                                       torch.autograd.grad(ref, amplitudes, retain_graph=True)[0])
        zero = D.from_real(torch.tensor([[1., 0.]]))
        teacher_zero = torch.tensor([[1., -torch.inf]])
        self.assertEqual(distillation_kl(zero, teacher_zero, 1.).x.item(), 0.)
        self.assertTrue(distillation_kl(zero, torch.ones_like(teacher_zero), 1.).is_nan())

    def check_model(self, device):
        torch.manual_seed(123)
        cfg = D16QwenConfig(vocab_size=31, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, indiff_eps="auto", indiff_rel=.1)
        model = D16QwenForCausalLM(cfg).to(device)
        ids = torch.tensor([[1, 4, 8, 9], [3, 5, 6, 2]], device=device)
        tokens = encode_token_ids(ids)
        with ExitStack() as stack:
            for name in ("wedge_softmax", "sampling_probabilities", "sampling_nll", "wedge_cross_entropy", "wedge_argmax"):
                stack.enter_context(patch.object(D, name, side_effect=AssertionError("Legacy readout used: "+name)))
            output = model(tokens, labels=tokens, sampling_temperature=1)
            torch.testing.assert_close(output.loss.x, output.nll)
            kl = distillation_kl(output.logits[:,:-1], torch.randn(2,3,31,device=device), 2., top_k=5)
            (output.loss.x + kl.x).backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(p.grad.isfinite().all())
            self.assertTrue(torch.equal(model.generate(tokens,2,use_cache=True).x,
                                        model.generate(tokens,2,use_cache=False).x))
            self.assertEqual(tuple(model.generate(tokens,2,do_sample=True).shape), (2,6))

    def test_student_uses_born_exclusively(self):
        self.check_model("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_model("cuda")


if __name__ == "__main__":
    unittest.main(verbosity=2)
