"""Measure constructive/cancelling terms in actual next-token readout, across training steps."""
import gc
import json
from pathlib import Path

import torch

from measure import D, FILES, HERE, RUN, encode_token_ids, load_d16_checkpoint


@torch.inference_mode()
def measure_stage(path, ids, rotations):
    model = load_d16_checkpoint(path).eval()
    h, _ = model.model(encode_token_ids(ids[:, :-1]))
    targets = ids[:, 1:]
    # The vocab head is complex-linear without a bias or conjugation.
    w = model.lm_head.weight.value()[targets]
    assert model.lm_head.bias is None and w.shape == h.shape
    ar, ai = h.unpack()
    br, bi = w.unpack()
    c = torch.complex(ar.double(), ai.double()) * torch.complex(br.double(), bi.double())
    total = c.sum(-1)
    incoherent = c.abs().square().sum(-1)
    assert (incoherent > 0).all()
    power_ratio = total.abs().square() / incoherent

    native = h.map_tensors(lambda t: t.unsqueeze(-2)) @ w.map_tensors(lambda t: t.unsqueeze(-1))
    re, im = native.unpack()
    observed = torch.complex(re.double(), im.double()).reshape_as(total)
    discrepancy = ((observed-total).abs().square().sum() / total.abs().square().sum()).sqrt().item()
    assert discrepancy < 2e-5
    rotated = torch.einsum("btd,sd->bts", c, rotations)
    randomized = rotated.abs().square() / incoherent[..., None]

    groups = {}
    for split, sel in [("archive",slice(0,4)), ("new",slice(4,None))]:
        real = power_ratio[sel].flatten()
        null = randomized[sel].mean(dim=(0,1))
        groups[split] = dict(median=float(real.quantile(.5)), mean=float(real.mean()),
                             stronger_than_incoherent=int((real>1).sum()), positions=real.numel(),
                             null_mean=float(null.mean()), null_q025=float(null.quantile(.025)),
                             null_q975=float(null.quantile(.975)),
                             fraction_null_ge_real_mean=float((null>=real.mean()).double().mean()))
    return dict(by_split=groups, native_relative_error=discrepancy,
                power_ratios=power_ratio.tolist(),
                mean_randomized_ratio_per_position=randomized.mean(-1).tolist())


def main():
    torch.set_num_threads(4)
    data = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
    assert len(data["ids"]) == 12 and len(data["ids"][0]) == 12
    ids = torch.tensor(data["ids"])
    seed = 8093
    draws = torch.randint(0, 8, (256,896), generator=torch.Generator().manual_seed(seed))
    theta = draws.double() * (torch.pi/4)
    rotations = torch.polar(torch.ones_like(theta), theta)
    result = dict(seed=seed, phase_draws=len(rotations), stages={})
    for name in FILES:
        result["stages"][name] = measure_stage(RUN/name, ids, rotations)
        print(name, result["stages"][name]["by_split"], flush=True)
        gc.collect()
    path = HERE/"interference.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
