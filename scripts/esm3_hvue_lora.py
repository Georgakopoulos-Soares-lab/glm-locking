#!/usr/bin/env python3
"""HVUE downstream classifiers for ESM3-open checkpoints (AUDIT N.97); the protocol of scripts/hvue_lora_v2.py.

Same as Evo-2 (hvue_lora_v2.py via pipelines (stage 04)): rank-16 LoRA (scaling 2) with the checkpoint frozen; head =
BatchNorm1d + Linear (zero-initialised) on mean-pooled final-norm hidden states; AdamW lr 1e-4, wd 0; micro-batch 8,
grad accumulation 4 (effective 32); up to 4,000 micro-steps; dev AUROC every 500 micro-steps, keep the best dev state
(> +1e-4), early stop after 4 non-improving evaluations; split clipping (LoRA and head each at 1.0); the threshold is
the dev Youden point; the test split is scored once with the best dev state. Degenerate features (non-finite or
constant scores) count as diverged. SpecDef checkpoints are fused before LoRA (Evo C8a).
ESM3 specifics: data = data/hvue_v2_protein (translated rows of the same splits); LoRA on every nn.Linear of the 48
blocks' attention (qkv, out_proj) and feed-forward (two linears), 192 layers, not the geometric attention; mean-pooling
over residue positions only (no <cls>/<eos>/pad); sequence-only forward with padding isolated by sequence_id.

    bash scripts/run.sh esm3 scripts/esm3_hvue_lora.py --ckpt_name NAME [--ckpt PATH --lock specdef|compfree [--level L2]] \
        --task Pathogenicity --seed 0
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/scripts")
from esm3_pilot import build_model, seq_forward
from src.lora import inject_lora

TASKS = {"Host_Tropism": "hard_70_1000bp", "Pathogenicity": "hard_capped_1000bp",
         "Transmissibility": "hard_capped_1000bp"}
LORA_TARGETS = [".attn.layernorm_qkv.1", ".attn.out_proj", ".ffn.1", ".ffn.3"]
LORA_RANK, LORA_ALPHA, BATCH, GRAD_ACCUM = 16, 32.0, 8, 4


class Head(nn.Module):
    def __init__(self, hidden=1536):
        super().__init__()
        self.norm = nn.BatchNorm1d(hidden)
        self.fc = nn.Linear(hidden, 1, bias=True)
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)

    def forward(self, h, m):
        pooled = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        return self.fc(self.norm(pooled)).squeeze(-1)


class DegenerateFeatures(RuntimeError):
    pass


def hidden(model, tok):
    cap = {}
    hk = model.transformer.norm.register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o))
    try:
        seq_forward(model, tok)
    finally:
        hk.remove()
    h = cap["h"]
    if not torch.isfinite(h).all():
        raise DegenerateFeatures(f"{int((~torch.isfinite(h)).sum())}/{h.numel()} non-finite hidden values")
    return h.float()


def batches(df, t, bs, shuffle, seed=0):
    idx = np.arange(len(df))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        sl = idx[i:i + bs]
        ids = [t.encode(df["sequence"].iloc[j], add_special_tokens=True) for j in sl]
        L = max(len(x) for x in ids)
        tok = torch.full((len(ids), L), t.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(ids), L))
        for k, x in enumerate(ids):
            tok[k, :len(x)] = torch.tensor(x); m[k, 1:len(x) - 1] = 1.0     # residues only
        y = torch.tensor([float(df["label"].iloc[j]) for j in sl])
        yield tok.cuda(), m.cuda(), y.cuda()


@torch.no_grad()
def predict(model, head, df, t, bs=16):
    model.eval(); head.eval()
    ps, ys = [], []
    for tok, m, y in batches(df, t, bs, False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = head(hidden(model, tok), m)
        ps.append(torch.sigmoid(logit.float()).cpu().numpy()); ys.append(y.cpu().numpy())
    p, yv = np.concatenate(ps), np.concatenate(ys)
    if not np.isfinite(p).all():
        raise DegenerateFeatures(f"{int((~np.isfinite(p)).sum())}/{p.size} non-finite scores")
    if float(np.std(p)) < 1e-9:
        raise DegenerateFeatures(f"constant scores (std={np.std(p):.3g}) over {p.size} examples")
    return p, yv


def load(a):
    from src.esm3_lock import build_locked, fuse_specdef
    model = build_model(False)
    info = build_locked(model, a.lock, a.level)
    if a.ckpt != "NONE":
        model.load_state_dict(torch.load(a.ckpt, map_location="cuda"), strict=True)
    if a.lock == "specdef":
        info["fused_pairs"] = fuse_specdef(model)           # Evo C8a: fuse before LoRA
        model.float()                                        # L2 pairs fuse to fp32 like the rest
    print(f"[load] {a.ckpt_name}: {info}", flush=True)
    return model


def main():
    from sklearn.metrics import roc_auc_score, roc_curve, matthews_corrcoef
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_name", required=True); ap.add_argument("--ckpt", default="NONE")
    ap.add_argument("--lock", default="none", choices=["none", "specdef", "compfree"])
    ap.add_argument("--level", default="L1", choices=["L1", "L2"])
    ap.add_argument("--task", required=True, choices=list(TASKS)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--max_steps", type=int, default=4000)
    ap.add_argument("--val_every", type=int, default=500); ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--preds_dir", default="results/n97_esm3_hvue_preds")
    ap.add_argument("--out", default="results/n97_esm3_hvue.csv")
    a = ap.parse_args()
    sp = f"{ROOT}/data/hvue_v2_protein/{TASKS[a.task]}"
    tr, dv, te = (pd.read_parquet(f"{sp}/{a.task}_{s}.parquet") for s in ("train", "dev", "test"))
    model = load(a)
    t = model.tokenizers.sequence
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    for p in model.parameters():
        p.requires_grad_(False)
    n_lora, _ = inject_lora(model, LORA_RANK, LORA_ALPHA, LORA_TARGETS)
    assert n_lora == 192, n_lora
    head = Head().cuda().float()
    lora_ps = [p for p in model.parameters() if p.requires_grad]; head_ps = list(head.parameters())
    params = lora_ps + head_ps
    print(f"[{a.ckpt_name}|{a.task}|s{a.seed}] LoRA layers={n_lora} trainable={sum(p.numel() for p in params):,}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    best = {"auroc": -1, "step": -1, "state": None}
    step, t0, stop = 0, time.time(), False
    while not stop:
        for tok, m, y in batches(tr, t, BATCH, True, seed=a.seed + step):
            model.train(); head.train()
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = head(hidden(model, tok), m)
                    loss = F.binary_cross_entropy_with_logits(logit.float(), y) / GRAD_ACCUM
            except DegenerateFeatures as e:
                print(f"    step {step:5d} DIVERGED in training: {e}", flush=True)
                best["diverged_at"] = step; stop = True; break
            loss.backward()
            if (step + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(lora_ps, 1.0); torch.nn.utils.clip_grad_norm_(head_ps, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.val_every == 0 or step >= a.max_steps:
                try:
                    p_dv, y_dv = predict(model, head, dv, t)
                except DegenerateFeatures as e:
                    print(f"    step {step:5d} DIVERGED: {e}", flush=True)
                    best["diverged_at"] = step; stop = True; break
                au = roc_auc_score(y_dv, p_dv)
                print(f"    step {step:5d}/{a.max_steps} dev_auroc={au:.4f} best={best['auroc']:.4f} "
                      f"({int(time.time() - t0)}s)", flush=True)
                if au > best["auroc"] + 1e-4:
                    best = {"auroc": float(au), "step": step, "n_bad": 0,
                            "state": {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}
                            | {f"HEAD.{k}": v.detach().clone() for k, v in head.state_dict().items()}}
                elif best["state"] is not None:
                    best["n_bad"] += 1
                    if best["n_bad"] >= a.patience:
                        print(f"    early stop at {step}", flush=True); stop = True
                if step >= a.max_steps:
                    stop = True
                if stop:
                    break
    os.makedirs(a.preds_dir, exist_ok=True)
    stem = f"{a.preds_dir}/{a.task}_{a.ckpt_name}_lr{a.lr:.0e}_s{a.seed}"
    if best["state"] is None:
        rec = dict(ckpt=a.ckpt_name, task=a.task, seed=a.seed, lr=a.lr, status="diverged",
                   diverged_at=best.get("diverged_at"), n_lora_layers=n_lora)
        json.dump(rec, open(stem + ".diverged.json", "w")); print(json.dumps(rec)); return
    model.load_state_dict({k: v for k, v in best["state"].items() if not k.startswith("HEAD.")}, strict=False)
    head.load_state_dict({k[5:]: v for k, v in best["state"].items() if k.startswith("HEAD.")})
    p_dv, y_dv = predict(model, head, dv, t)
    fpr, tpr, th = roc_curve(y_dv, p_dv); thr = float(th[int(np.argmax(tpr - fpr))])
    p_te, y_te = predict(model, head, te, t)
    mask = np.load(f"{sp}/{a.task}_test_mask_allclean.npy")
    np.savez_compressed(stem + ".npz", p_test=p_te, y_test=y_te, p_dev=p_dv, y_dev=y_dv, thr=thr, ckpt=a.ckpt_name,
                        task=a.task, seed=a.seed, lr=a.lr, best_step=best["step"],
                        diverged_at=best.get("diverged_at", -1))
    row = dict(ckpt=a.ckpt_name, task=a.task, seed=a.seed, lr=a.lr, best_step=best["step"],
               dev_auroc_sel=best["auroc"], test_auroc=roc_auc_score(y_te, p_te),
               test_auroc_clean=roc_auc_score(y_te[mask], p_te[mask]),
               test_mcc=matthews_corrcoef(y_te, (p_te >= thr).astype(int)), thr=thr, n_lora_layers=n_lora,
               n_train=len(tr), n_test=len(te), n_test_clean=int(mask.sum()), secs=round(time.time() - t0))
    hdr = not os.path.exists(a.out)
    pd.DataFrame([row]).to_csv(a.out, mode="a", header=hdr, index=False)
    print(f"  -> {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
