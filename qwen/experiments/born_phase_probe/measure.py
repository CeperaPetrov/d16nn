"""Frozen-checkpoint tests of Born normalization and relative phase in native model2."""
import ast
import gc
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
RUN = HERE.parents[2] / "runs" / "model2_gate_step_20261125"
PROPOSAL = HERE / "proposal" / "d16_complex.py"
sys.path[:0] = [str(PROPOSAL.parent), str(SRC)]

from d16_complex import D16ComplexTensor as D
from d16_qwen_importer import load_d16_checkpoint
from d16_qwen_model2 import encode_token_ids

NEW_TEXTS = [
    "Before the museum opened, the guard walked through every room and checked the windows.",
    "In the kitchen the small kettle started to whistle as the water boiled.",
    "Each winter the local library collects warm coats and shoes for its visitors.",
    "During the night a strong wind pushed the boat away from the narrow pier.",
    "Утром сосед открыл окно и увидел на мокрой дороге велосипед с красной корзиной.",
    "Перед поездкой проводник проверил билеты и помог девочке найти своё место у окна.",
    "Молодая художница поставила высокий мольберт возле стены и смешала две краски.",
    "После дождя на тропинке остались следы лисы, которая прошла вдоль ручья.",
]
FILES = ["imported.pt", "step-0001.pt", "step-0002.pt"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(obj):
    tmp = HERE / "results.tmp"
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(HERE / "results.json")


def validate_proposal():
    original = ast.parse((SRC / "d16_complex.py").read_text(encoding="utf-8-sig"))
    proposal = ast.parse(PROPOSAL.read_text(encoding="utf-8-sig"))
    def drop_born(tree):
        cls, = [c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)
                and c.name == "D16ComplexTensor" and any(getattr(m, "name", "") == "wedge_born" for m in c.body)]
        cls.body = [m for m in cls.body if getattr(m, "name", "") != "wedge_born"]
    drop_born(proposal)
    assert ast.dump(original) == ast.dump(proposal), "Review source differences before comparing checkpoints"

    def real(values):
        x = torch.tensor(values, dtype=torch.float64)
        return D.pack(x, torch.zeros_like(x))

    z = real([[2, 1, 0], [0, 0, 0]])
    expected = torch.tensor([[.8, .2, 0], [0, 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(z.wedge_born().x, expected)
    assert z.wedge_born().is_zero()[1].all()
    torch.testing.assert_close(z.wedge_born(z.x >= 0, zero_policy="uniform").x[1],
                               torch.full_like(z.x[1], 1/3))
    mask = torch.tensor([[True, False, False], [False, False, False]])
    torch.testing.assert_close(z.wedge_born(mask, zero_policy="uniform").x,
                               real([[1, 0, 0], [0, 0, 0]]).x)
    undefined = real([[1, float("nan")]])
    assert undefined.wedge_born().is_nan().all()
    torch.testing.assert_close(undefined.wedge_born(torch.tensor([[True, False]])).x, real([[1, 0]]).x)
    for op in range(16):
        torch.testing.assert_close(z.apply_group_op(op).wedge_born().x, expected)
    for factor in [1e-150, 1e150]:
        torch.testing.assert_close((z * factor).wedge_born().x, expected)
    torch.testing.assert_close(z.wedge_born(eps=1).x, real([[1, 0, 0], [0, 0, 0]]).x)
    torch.testing.assert_close(z.wedge_born(eps="auto", rel=1).x, real([[1, 0, 0], [0, 0, 0]]).x)
    x = torch.tensor([[2., 3., 1.]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[.2, .4, .1]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: D.pack(a, b).wedge_born().x, (x, y))
    # Negative tensor thresholds are squared in the proposal, unlike negative Python scalars.
    diff_eps = (z.wedge_born(eps=-1.).x - z.wedge_born(eps=torch.tensor(-1.)).x).abs().max()
    return dict(only_method_added=True, forward_mask_scale_and_gradient_checks="passed",
                negative_scalar_vs_tensor_max_difference=diff_eps.item())


def record_outputs(logits, targets, reference=None):
    rows = []
    soft_rows = []
    for doc, target in enumerate(targets):
        z = logits[doc]
        ps = z.wedge_softmax().x
        pb = z.wedge_born()
        assert not z.is_nan().any() and not pb.is_nan().any()
        assert (ps.sum(-1) - 1).abs().max() < 3e-6 and (pb.x.sum(-1) - 1).abs().max() < 3e-6
        row = {}
        for key, probs in [("softmax", ps), ("born", pb.x)]:
            p = probs.gather(-1, target[:, None]).squeeze(1).double()
            assert (p > 0).all(), "Zero-probability target, report infinite NLL explicitly"
            row[key] = dict(nll=(-p.log()).mean().item(), correct=int((probs.argmax(-1) == target).sum()),
                            zero_targets=int((p == 0).sum()))
        row["top1_disagreements_between_readouts"] = int((ps.argmax(-1) != pb.x.argmax(-1)).sum())
        if reference is not None:
            row["tv_vs_baseline"] = (ps-reference[doc]).abs().sum(-1).mean().item()/2
        rows.append(row)
        soft_rows.append(ps)
    by_split = {}
    for split, rr in [("archive", rows[:4]), ("new", rows[4:])]:
        group = {}
        for k in ("softmax", "born"):
            nll = sum(r[k]["nll"] for r in rr)/len(rr)
            group[k] = dict(nll=nll, ppl=math.exp(nll), correct=sum(r[k]["correct"] for r in rr),
                            predictions=len(rr)*targets.shape[1])
        if reference is not None:
            group["tv_vs_baseline"] = sum(r["tv_vs_baseline"] for r in rr)/len(rr)
        by_split[split] = group
    return dict(by_split=by_split, documents=rows), soft_rows


def norm_diff(a, b):
    ar, ai = a.unpack()
    br, bi = b.unpack()
    diff = (ar.double()-br).square().sum() + (ai.double()-bi).square().sum()
    base = br.double().square().sum() + bi.double().square().sum()
    return (diff/base).sqrt().item()


def intervene(h, signs, mode):
    if mode == "global_45":
        return h.apply_group_op(1)
    if mode == "relative_45":
        rotation = torch.where(signs > 0, h.apply_group_op(1).rotation, h.apply_group_op(7).rotation)
        return D(h.x, h.y, rotation)
    if mode == "radial_matched":
        return h * (1 + signs * (2 * math.sin(math.pi / 8)))
    raise ValueError(mode)


@torch.inference_mode()
def measure(path, ids, expected, last):
    model = load_d16_checkpoint(path).eval()
    assert model.config.mlp_activation == "gate" and not model.config.mlp_bias and model.config.indiff_eps == 0
    assert len(model.model.layers) == 24 and model.lm_head.bias is None
    ids_in, targets = encode_token_ids(ids[:, :-1]), ids[:, 1:]
    result = {}
    base = None
    for attention in ("softmax", "born"):
        count = 0
        zero_rows = 0
        method = D.wedge_softmax if attention == "softmax" else D.wedge_born
        def attention_weights(scores, allowed, **kwargs):
            nonlocal count, zero_rows
            count += 1
            w = method(scores, allowed, **kwargs)
            assert not w.is_nan().any()
            zero_rows += int((w.x.sum(-1) == 0).sum())
            return w

        probes = {}
        def keep_io(module, args, out):
            probes[module] = (args[0][:2, :3], out[:2, :3])
        hooks = []
        if last and attention == "softmax":
            hooks = [model.model.layers[i].mlp.register_forward_hook(keep_io) for i in [0,12,23]]
        try:
            with patch.object(D, "wedge_softmax", attention_weights):
                h, _ = model.model(ids_in)
        finally:
            for hook in hooks:
                hook.remove()
        assert count == len(model.model.layers)
        logit = model.lm_head(h)
        metrics, probs = record_outputs(logit, targets, base)
        del logit
        result[attention] = dict(**metrics, calls=count, zero_attention_rows=zero_rows)
        print(path.name, attention, metrics["by_split"], flush=True)
        if attention == "softmax":
            observed = metrics["by_split"]["archive"]["softmax"]["nll"]
            old_ids = encode_token_ids(ids[:4])
            archived_shape = model(old_ids, labels=old_ids, sampling_temperature=1.0).nll.item()
            result["archive_replay"] = dict(stored=expected, same_shape_replay=archived_shape, mixed_batch=observed)
            print("Historical baseline", result["archive_replay"], flush=True)
            result["baseline_nll_abs_difference_vs_archive"] = abs(observed - expected)
            base = probs
            if last:
                layer_errors = {}
                for i in [0,12,23]:
                    mlp = model.model.layers[i].mlp
                    x, y = probes[mlp]
                    layer_errors[str(i)] = norm_diff(mlp(x.apply_group_op(1)), y.apply_group_op(2))
                result["gate_phase_double_relative_error"] = layer_errors
                generator = torch.Generator().manual_seed(42017)
                d = h.shape[-1]
                signs = torch.ones(d)
                signs[torch.randperm(d, generator=generator)[:d//2]] = -1
                result["readout_interventions"] = {}
                for mode in ["global_45", "relative_45", "radial_matched"]:
                    changed = intervene(h, signs, mode)
                    change = norm_diff(changed, h)
                    assert abs(change - 2*math.sin(math.pi/8)) < 1e-5
                    measurements, _unused = record_outputs(model.lm_head(changed), targets, base)
                    del _unused
                    result["readout_interventions"][mode] = dict(**measurements, relative_input_change=change)
                    print(mode, measurements["by_split"], flush=True)
    return result


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    checks = validate_proposal()
    m1 = json.loads((RUN/"metrics.json").read_text(encoding="utf-8"))
    m2 = json.loads((RUN/"metrics-step-0002.json").read_text(encoding="utf-8"))
    assert m1["tokens"] == m2["tokens"]
    tokenizer = AutoTokenizer.from_pretrained(m1["source"], local_files_only=True)
    fresh = [tokenizer.encode(t, add_special_tokens=False)[:12] for t in NEW_TEXTS]
    assert all(len(r) == 12 for r in fresh)
    ids = torch.tensor(m1["tokens"]["held_out"] + fresh)
    assert len(set(map(tuple,ids.tolist()+m1["tokens"]["train"]))) == 16
    expected = [m1["before"], m1["after"], m2["after"]]
    result = dict(checks=checks, source_sha256={p.name: sha(p) for p in
                  [PROPOSAL, SRC/"d16_qwen_importer.py",SRC/"d16_qwen_model2.py",SRC/"d16_parameter.py"]},
                  production_complex_sha256=sha(SRC/"d16_complex.py"), proposal_sha256=sha(PROPOSAL),
                  torch=str(torch.__version__), python=platform.python_version(), threads=4,
                  model_seed=42, phase_seed=42017, ids=ids.tolist(), new_texts=NEW_TEXTS, archive=str(RUN), stages={})
    for name, old in zip(FILES, expected):
        path = RUN/name
        result["stages"][name] = dict(sha256=sha(path), **measure(path,ids,old["held_out"]["nll"],name==FILES[-1]))
        write(result)
        gc.collect()
    print("Completed", flush=True)


if __name__ == "__main__":
    main()
