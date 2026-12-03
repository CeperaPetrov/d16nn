import inspect, sys, torch
from pathlib import Path
from transformers import AutoTokenizer

sys.path.insert(0, r"qwen\src")
import d16_qwen_model2 as m

ckpt_path = Path(r"runs\d16_12L_bilinear_auto025_stage2\best.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
cfg_dict = ckpt["config"] if isinstance(ckpt.get("config"), dict) else vars(ckpt["config"])
cfg = m.D16QwenConfig(**{k: v for k, v in cfg_dict.items() if k in inspect.signature(m.D16QwenConfig).parameters})

model = m.D16QwenForCausalLM(cfg)
if isinstance(ckpt, dict):
    sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
else:
    sd = ckpt
model.load_state_dict(sd, strict=True)
model.to("cuda").eval()

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
val_ids = tok(Path(r"data\val.txt").read_text(encoding="utf-8"), add_special_tokens=False).input_ids

samples = []
for idx, start in enumerate([0, len(val_ids) // 3, (2 * len(val_ids)) // 3], 1):
    samples.append((f"VAL #{idx}", val_ids[start : start + 32], val_ids[start + 32 : start + 72]))

fact_prompt = "Project code: ZETA-42. Secret key: 9184. Question: What is the secret key? Answer:"
samples.append(("RECALL", tok(fact_prompt, add_special_tokens=False).input_ids, None))

gen_params = inspect.signature(model.generate).parameters
with torch.no_grad():
    for name, prefix_ids, ref_ids in samples:
        inp = torch.tensor([prefix_ids], device="cuda", dtype=torch.long)
        kw = {
            k: v for k, v in dict(
                max_new_tokens=40,
                temperature=0.8,
                top_k=40,
                do_sample=True,
                eos_token_id=tok.eos_token_id,
            ).items() if k in gen_params
        }
        try:
            out = model.generate(inp, **kw)
        except Exception:
            out = model.generate(m.encode_token_ids(inp), **kw)
        if hasattr(out, "x"):
            out = out.x.long()
        gen_ids = out[0, len(prefix_ids):].tolist() if out.shape[1] > len(prefix_ids) else out[0].tolist()
        print(f"=== {name} ===")
        print("PREFIX:", repr(tok.decode(prefix_ids)))
        print("D16:   ", repr(tok.decode(gen_ids, skip_special_tokens=True)))
        if ref_ids is not None:
            print("REF:   ", repr(tok.decode(ref_ids)))
