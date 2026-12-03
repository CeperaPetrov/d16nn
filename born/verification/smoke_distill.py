"""Run two CPU updates with a real local teacher, pausing and resuming between steps."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from d16_model import D16QwenConfig, D16QwenForCausalLM, encode_token_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="d16-born-") as work:
        root = Path(work)
        train = root / "train.txt"
        valid = root / "validation.txt"
        out = root / "run"
        train.write_text("A small bird flew over the river and landed on a stone.\n" * 6, encoding="utf-8")
        valid.write_text("The baker opened the window while the bread cooled on the table.\n" * 4, encoding="utf-8")
        cmd = [sys.executable, "-B", str(SRC / "d16_qwen_distill.py"),
               "--teacher-dir", str(args.teacher.resolve()), "--local-files-only",
               "--train-text", str(train), "--validation-text", str(valid), "--output-dir", str(out),
               "--device", "cpu", "--teacher-device", "cpu", "--cpu-threads", "4",
               "--num-layers", "2", "--hidden-size", "56", "--intermediate-size", "64",
               "--train-blocks", "2", "--validation-blocks", "1", "--sequence-length", "8",
               "--batch-size", "1", "--grad-accum-steps", "1", "--epochs", "1",
               "--distill-top-k", "32", "--warmup-steps", "0", "--learning-rate", "1e-4"]
        subprocess.run(cmd + ["--stop-after-step", "1"], check=True)
        first = torch.load(out / "latest.pt", weights_only=True, map_location="cpu")
        assert first["training_state"]["step"] == 1
        subprocess.run(cmd + ["--resume"], check=True)
        events = [json.loads(s) for s in (out / "training_log.jsonl").read_text(encoding="utf-8").splitlines()]
        steps = [e for e in events if e["event"] == "step"]
        assert [e["step"] for e in steps] == [1, 2]
        assert all(e["grad_norm"] > 0 for e in steps)
        assert any(e["event"] == "resume" and e["step"] == 1 for e in events)
        assert events[-1]["event"] == "complete"
        last = torch.load(out / "latest.pt", weights_only=True, map_location="cpu")
        assert last["metadata"]["config"]["normalization"] == "born"
        changed_groups = []
        for prefix in ("model.embed_tokens.", "model.layers.0.", "model.layers.1.", "model.norm."):
            assert any(not torch.equal(val, first["state_dict"][key]) for key, val in last["state_dict"].items()
                       if key.startswith(prefix) and key.endswith((".x", ".y"))), prefix
            changed_groups.append(prefix)
        best = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
        model = D16QwenForCausalLM(D16QwenConfig(**best["config"]))
        model.load_state_dict(best["state_dict"], strict=True)
        torch.set_num_threads(4)
        ids = encode_token_ids(torch.tensor([[32, 113, 41]]))
        with torch.inference_mode():
            for sample in (False, True):
                generated = model.generate(ids, max_new_tokens=2, do_sample=sample)
                assert generated.shape == (1, 5)
        report = {"teacher": args.teacher.name, "torch":str(torch.__version__), "device":"cpu",
                  "steps":steps, "resumed_at_step":1, "changed_groups_after_resume":changed_groups,
                  "initial_validation":events[-1]["baseline"], "final_validation":best["validation"],
                  "generated_from_best":["greedy", "sample"], "normalization":best["config"]["normalization"]}
        if args.report:
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
