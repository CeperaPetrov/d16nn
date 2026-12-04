# audit_born_rank.py
from pathlib import Path
import sys
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("born/src").resolve()))
from d16_model import D16QwenConfig, D16QwenForCausalLM, encode_token_ids
from d16_qwen_distill import (
    _distillation_kl_from_topk,
    _load_teacher_model,
    _teacher_forward,
    sample_blocks,
)

CKPT_PATH = Path("runs/d16_born_12L_bilinear_B2_T1/best.pt")
TRAIN_TXT = Path("data/train.txt")
VAL_TXT = Path("data/val.txt")
TEACHER_ID = "Qwen/Qwen2.5-0.5B"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
cfg = D16QwenConfig(**ckpt["config"])
model = D16QwenForCausalLM(cfg)
model.load_state_dict(ckpt["state_dict"])
model = model.to(device=DEVICE, dtype=torch.bfloat16).eval()

# 1. Тонкое QR-разложение выходной матрицы W (V x d_complex) и leverage scores P_kk
with torch.no_grad():
    w_re, w_im = model.lm_head.weight.value().to(torch.float32).unpack()
    W = torch.complex(w_re, w_im)  # [151936, 448]
    Q, R = torch.linalg.qr(W, mode="reduced")
    P_diag = (Q.real.square() + Q.imag.square()).sum(dim=-1)  # P_kk
    rank_eff = float(P_diag.sum().item())
    del W, Q, R

print(f"=== Leverage scores P_kk (V={P_diag.numel()}, d={cfg.complex_hidden_size}) ===")
print(f"sum(P_kk) = {rank_eff:.2f} | min={P_diag.min():.2e} | med={P_diag.median():.2e} | "
      f"p90={P_diag.quantile(0.9):.2e} | p99={P_diag.quantile(0.99):.2e} | max={P_diag.max():.4f}")

# 2. Связь P_kk с частотами токенов в train.txt
tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID)
train_ids = torch.tensor(
    tokenizer(TRAIN_TXT.read_text(encoding="utf-8"), add_special_tokens=False).input_ids,
    dtype=torch.long,
)
counts = torch.bincount(train_ids, minlength=cfg.vocab_size)
seen = counts > 0
P_cpu = P_diag.cpu()
top100 = torch.topk(counts, 100).indices
print(f"Seen tokens in train.txt: {int(seen.sum())} / {cfg.vocab_size} ({seen.float().mean()*100:.1f}%)")
print(f"P_kk mass on SEEN tokens:   {P_cpu[seen].sum():.2f} / {rank_eff:.2f} ({P_cpu[seen].sum()/rank_eff*100:.1f}%)")
print(f"P_kk mass on UNSEEN tokens: {P_cpu[~seen].sum():.2f} / {rank_eff:.2f} ({P_cpu[~seen].sum()/rank_eff*100:.1f}%)")
print(f"Mean P_kk: unseen={P_cpu[~seen].mean():.5f} | seen={P_cpu[seen].mean():.5f} | top-100={P_cpu[top100].mean():.5f}")

# 3. Точное разложение валидационной NLL = E[-log P_tt] + E[-log u_t]
val_blocks, _ = sample_blocks(VAL_TXT, tokenizer, count=24, length=128, seed=43)
neg_log_p_list, neg_log_p_b3_list, neg_log_P_list, u_list = [], [], [], []
unseen_mask = (~seen).to(DEVICE)
unseen_mass_b2, unseen_mass_b3 = [], []

with torch.no_grad():
    for block in val_blocks.split(3):
        ids = block.to(DEVICE)
        out = model(input_ids=encode_token_ids(ids))
        log_p = out.logits[:, :-1, :].born_log_probabilities(1.0)
        log_p_b3 = 2.0 * log_p
        log_p_b3 = log_p_b3 - torch.logsumexp(log_p_b3, dim=-1, keepdim=True)

        targets = ids[:, 1:]
        lp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        lp_b3 = log_p_b3.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        lP = P_diag[targets].clamp_min(1e-30).log()

        neg_log_p_list.append(-lp.reshape(-1).cpu())
        neg_log_p_b3_list.append(-lp_b3.reshape(-1).cpu())
        neg_log_P_list.append(-lP.reshape(-1).cpu())
        u_list.append((lp - lP).exp().reshape(-1).cpu())

        unseen_mass_b2.append(log_p.exp()[..., unseen_mask].sum(dim=-1).reshape(-1).cpu())
        unseen_mass_b3.append(log_p_b3.exp()[..., unseen_mask].sum(dim=-1).reshape(-1).cpu())

nll = torch.cat(neg_log_p_list)
nll_b3 = torch.cat(neg_log_p_b3_list)
floor_W = torch.cat(neg_log_P_list)
u = torch.cat(u_list)
underutil = nll - floor_W
um_b2 = torch.cat(unseen_mass_b2)
um_b3 = torch.cat(unseen_mass_b3)

qs = torch.quantile(u, torch.tensor([0.01, 0.05, 0.10, 0.50, 0.90]))
print("\n=== Exact Val NLL Decomposition (24 blocks, seed=42) ===")
print(f"Actual Val NLL (B2 |z|^2): {nll.mean():.4f} (PPL = {nll.mean().exp():.1f})")
print(f"Frozen B3 readout (|z|^4): {nll_b3.mean():.4f} (PPL = {nll_b3.mean().exp():.1f})")
print(f"Matrix W floor (-lnP):     {floor_W.mean():.4f} (PPL = {floor_W.mean().exp():.1f})")
print(f"Underutil (-ln u):         {underutil.mean():.4f} (mean u = {u.mean():.4f}, geom u = {(-underutil.mean()).exp():.4f})")
print(f"u quantiles [1/5/10/50/90%]: {qs[0]:.4f} / {qs[1]:.4f} / {qs[2]:.4f} / {qs[3]:.4f} / {qs[4]:.4f}")
print(f"Unseen vocab prob mass:    B2 = {um_b2.mean()*100:.2f}% | Frozen B3 = {um_b3.mean()*100:.2f}%")

# 4. Сравнение норм и косинуса градиентов CE(T=1) и KL(T=2) на одном микробатче
teacher = _load_teacher_model(TEACHER_ID, torch.bfloat16, DEVICE)
sample = val_blocks[:3]
payload, _ = _teacher_forward(teacher, sample, DEVICE, DEVICE, temperature=1.0, top_k=128)
_, t_idx, t_p, t_log_p = payload
ids = sample.to(DEVICE)

def flat_grad(loss_scalar):
    model.zero_grad(set_to_none=True)
    loss_scalar.backward()
    grads = [p.grad.detach().float().reshape(-1) for p in model.parameters() if p.grad is not None]
    return torch.cat(grads)

model.train()
out1 = model(input_ids=encode_token_ids(ids), labels=encode_token_ids(ids))
g_ce = flat_grad(0.5 * out1.loss.x.float())
del out1

out2 = model(input_ids=encode_token_ids(ids))
kl = _distillation_kl_from_topk(out2.logits[:, :-1, :], t_idx, t_p, t_log_p, temperature=1.0)
g_kl = flat_grad(0.5 * kl.x.float())
del out2

cos_sim = float(torch.dot(g_ce, g_kl) / (g_ce.norm() * g_kl.norm() + 1e-12))
print("\n=== Gradient Audit on 1 micro-batch (weighted: 0.5*CE vs 2.0*KL@T=2) ===")
print(f"||grad(0.5*CE)|| = {g_ce.norm():.4f} | ||grad(2.0*KL)|| = {g_kl.norm():.4f} | "
      f"ratio KL/CE = {g_kl.norm()/g_ce.norm():.3f} | cos(g_ce, g_kl) = {cos_sim:+.4f}")