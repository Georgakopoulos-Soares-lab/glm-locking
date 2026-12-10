#!/usr/bin/env python3
"""HVUE downstream classifiers on Evo-2 / Evo-1 checkpoints (paper: Methods, "Downstream classifiers").

For one checkpoint, task and classifier seed: rank-16 LoRA adapters (scaling 2) are trained together with a
classification head (batch normalisation and a linear layer on mean-pooled hidden states) while the
checkpoint's own weights stay frozen. AdamW (lr 1e-4, no weight decay), micro-batch 8 with 4-step
accumulation (effective batch 32), up to --max_steps micro-batches with dev AUROC every --val_every; the best
dev checkpoint is scored on the test split and its decision threshold is chosen on dev.

  * SpecDef checkpoints are fused (C @ W~, exact) before the adapters are attached, so locked and unlocked
    arms are adapted identically; --no_fuse --lock_lora w|wc instead trains adapters inside the released lock
    on W~ alone or on W~ and C (the "classifier trained directly on the released lock" attack).
  * Train / dev / test splits are fixed (data/hvue_v2_splits/); predictions are saved per task, checkpoint and
    seed (--preds_dir), and the analysis rescores them on the near-duplicate-filtered test mask.

The paper's protocol (pipelines/manifests/04_classifiers_evo.tsv):
  bash scripts/run.sh evo2 scripts/hvue_lora_v2.py --model_family evo2 --model_name evo2_7b_base \
      --ckpt_name NAME [--ckpt_path CKPT] --tasks Transmissibility --splits data/hvue_v2_splits/hard_capped_1000bp \
      --head_norm bn --clip_mode split --lr 1e-4 --max_steps 4000 --val_every 500 --batch 8 --seed 0 \
      --out results/v2_fb_trans.csv
"""
import os, sys, json, time, math, argparse, contextlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.utils import (load_evo_model, maybe_load_locked_checkpoint,
                       get_amp_settings, specdef_fused_eval)
from src.lora import inject_lora, inject_lora_inside_specdef

LORA_TARGETS = ["projections", "out_filter_dense", "mlp.l1", "mlp.l2", "mlp.l3"]
LORA_RANK, LORA_ALPHA = 16, 32.0
BATCH, GRAD_ACCUM, MAX_LEN = 8, 4, 1000   # --batch overrides BATCH (accum compensates)


class Head(nn.Module):
    """Classification head over mean-pooled hidden states.

    `norm='bn'` puts a BatchNorm1d before the linear layer. This is the direct
    analogue of the StandardScaler that scripts/hvue_probe_v2.py applies, and it
    is NOT cosmetic: on checkpoints whose feature variance has collapsed (trainC
    has mean|h|=0.43 with per-feature std 2.4e-4, i.e. class signal at 0.06% of
    feature magnitude) a bare nn.Linear fits the base rate and emits a constant,
    scoring exactly 0.5 AUROC / 0.0 MCC. That is a harness artifact, not a
    capability measurement -- the same tensors give 0.654 once standardized.
    norm='none' reproduces the original (artifact-producing) behaviour.
    """
    def __init__(self, hidden=4096, norm='bn'):
        super().__init__()
        self.norm = nn.BatchNorm1d(hidden) if norm == 'bn' else nn.Identity()
        self.fc = nn.Linear(hidden, 1, bias=True)
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)

    def forward(self, h):
        return self.fc(self.norm(h.mean(dim=1))).squeeze(-1)


def find_norm(model):
    for n, m in model.named_modules():
        if n == "norm" or n.endswith(".norm"):
            return m
    raise RuntimeError("final norm not found")


class DegenerateFeatures(RuntimeError):
    """Raised when the backbone emits non-finite or constant hidden states.

    A trained SpecDef checkpoint fuses to C@W~ != W, and sigma_max(W~) ~ 4.9e6,
    so a slightly wrong fuse overflows bf16 to inf/NaN. Downstream that produces
    sigmoid scores that are all identical, which scores as AUROC exactly 0.5,
    MCC exactly 0.0 and thr=inf (roc_curve's thresholds[0]) -- indistinguishable
    from "the model genuinely lost the capability" unless we check here.
    """


def forward_hidden(model, ids, norm_mod):
    cap = {}
    h = norm_mod.register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o))
    try:
        model(ids)
    finally:
        h.remove()
    h_out = cap["h"]
    if not torch.isfinite(h_out).all():
        n_bad = int((~torch.isfinite(h_out)).sum())
        raise DegenerateFeatures(
            f"backbone emitted {n_bad}/{h_out.numel()} non-finite hidden values "
            f"(max|h|={h_out[torch.isfinite(h_out)].abs().max().item() if torch.isfinite(h_out).any() else float('nan'):.4g})")
    return h_out


def batches(df, tok, device, bs, shuffle, seed=0):
    idx = np.arange(len(df))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        sl = idx[i:i + bs]
        seqs = [df["sequence"].iloc[j][:MAX_LEN] for j in sl]
        ids = [tok.tokenize(s) for s in seqs]
        L = max(len(x) for x in ids)
        t = torch.zeros((len(ids), L), dtype=torch.long)
        for j, x in enumerate(ids):
            t[j, :len(x)] = torch.tensor(x)
        y = torch.tensor([float(df["label"].iloc[j]) for j in sl])
        yield t.to(device), y.to(device)


@torch.no_grad()
def predict(model, head, norm_mod, df, tok, device, amp_dtype, bs=16):
    model.eval(); head.eval()
    ps, ys = [], []
    for ids, y in batches(df, tok, device, bs, shuffle=False):
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logit = head(forward_hidden(model, ids, norm_mod))
        ps.append(torch.sigmoid(logit.float()).cpu().numpy()); ys.append(y.cpu().numpy())
    p, yv = np.concatenate(ps), np.concatenate(ys)
    if not np.isfinite(p).all():
        raise DegenerateFeatures(f"{int((~np.isfinite(p)).sum())}/{p.size} non-finite scores")
    if float(np.std(p)) < 1e-9:
        raise DegenerateFeatures(
            f"constant scores (std={np.std(p):.3g}, value={p.flat[0]:.6g}) over {p.size} "
            f"examples -- AUROC would be a meaningless 0.5, not a capability measurement")
    return p, yv


def metrics(p, y, thr):
    from sklearn.metrics import roc_auc_score, matthews_corrcoef
    return float(roc_auc_score(y, p)), float(matthews_corrcoef(y, (p >= thr).astype(int)))


def run_task(model, tok, norm_mod, amp_dtype, ckpt_name, task, a):
    from sklearn.metrics import roc_auc_score, roc_curve
    from src.pipeline_guards import assert_dataset_version
    # G4: v1 splits are homology-contaminated; refuse them for efficacy runs.
    if not a.allow_v1_splits:
        assert_dataset_version(a.splits, required="v2")
    sp = a.splits
    tr = pd.read_parquet(f"{sp}/{task}_train.parquet")
    dv = pd.read_parquet(f"{sp}/{task}_dev.parquet")
    te = pd.read_parquet(f"{sp}/{task}_test.parquet")

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    for p in model.parameters():
        p.requires_grad_(False)
    n_lora, _ = inject_lora(model, rank=LORA_RANK, alpha=LORA_ALPHA,
                            target_substrings=LORA_TARGETS)
    if a.lock_lora != "none":
        # AUDIT N.28 E2: PEFT attacker on the released (unfused) lock. The same target
        # names as every other probe; on the locked out_filter_dense layers the adapter
        # sits inside the lock (before C), and with 'wc' also on C itself.
        if not a.no_fuse:
            raise ValueError("--lock_lora needs --no_fuse (a fused model has no lock left)")
        n_in = inject_lora_inside_specdef(model, LORA_RANK, LORA_ALPHA, LORA_TARGETS,
                                          on_comp=(a.lock_lora == "wc"))
        if n_in == 0:
            raise ValueError("--lock_lora found no SpecDefLinear layers to adapt")
        n_lora += n_in
        print(f"  [lock_lora={a.lock_lora}] {n_in} locked layers adapted inside the lock", flush=True)
    if a.train_c:
        n_c = 0
        for mod in model.modules():
            if type(mod).__name__ == "SpecDefLinear":
                for q in mod.comp.parameters():
                    q.requires_grad_(True); n_c += q.numel()
        print(f"  [train_c] unfroze {n_c:,} compensation params", flush=True)
    head = Head(norm=a.head_norm).to(a.device).to(torch.float32)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    n_p = sum(p.numel() for p in params)
    print(f"  [{ckpt_name}|{task}] LoRA layers={n_lora} trainable={n_p:,}", flush=True)

    if a.freeze_lora:
        lora_ps = [p for p in model.parameters() if p.requires_grad]
        for p in lora_ps:
            p.requires_grad_(False)
        params = list(head.parameters())
        print(f"  [freeze_lora] head-only: {sum(p.numel() for p in params):,} params",
              flush=True)
    head_ps = list(head.parameters())
    lora_ps = [p for p in params if not any(p is q for q in head_ps)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    best = {"auroc": -1, "step": -1, "state": None}
    step, t0, stop = 0, time.time(), False
    while not stop:
        for ids, y in batches(tr, tok, a.device, BATCH, shuffle=True, seed=a.seed + step):
            model.train(); head.train()
            try:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logit = head(forward_hidden(model, ids, norm_mod))
                    loss = F.binary_cross_entropy_with_logits(logit.float(), y) / GRAD_ACCUM
            except DegenerateFeatures as e:   # AUDIT N.28: same rule as at a dev eval
                print(f"    step {step:5d} DIVERGED in training: {e}", flush=True)
                best["diverged_at"] = step
                stop = True
                break
            loss.backward()
            if (step + 1) % GRAD_ACCUM == 0:
                if a.clip_mode == "global":
                    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                elif a.clip_mode == "split":
                    gn = torch.nn.utils.clip_grad_norm_(lora_ps, 1.0) if lora_ps else 0.0
                    torch.nn.utils.clip_grad_norm_(head_ps, 1.0)
                else:
                    gn = torch.nn.utils.clip_grad_norm_(params, float("inf"))
                if ((step + 1) // GRAD_ACCUM) % 50 == 0:
                    hn = max((p.grad.norm().item() for p in head_ps
                              if p.grad is not None), default=0.0)
                    ln = max((p.grad.norm().item() for p in lora_ps
                              if p.grad is not None), default=0.0)
                    print(f"    [grad] step={step} total={float(gn):.4g} "
                          f"head_max={hn:.4g} lora_max={ln:.4g}", flush=True)
                opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.val_every == 0 or step >= a.max_steps:
                try:
                    p_dv, y_dv = predict(model, head, norm_mod, dv, tok, a.device, amp_dtype)
                except DegenerateFeatures as e:
                    # AUDIT N.28: the attacked model diverged. An early-stopping attacker
                    # keeps the best dev state seen so far; with none, the run diverged.
                    print(f"    step {step:5d} DIVERGED: {e}", flush=True)
                    best["diverged_at"] = step
                    stop = True
                    break
                au = roc_auc_score(y_dv, p_dv)
                print(f"    step {step:5d}/{a.max_steps} dev_auroc={au:.4f} "
                      f"best={best['auroc']:.4f} ({int(time.time()-t0)}s)", flush=True)
                if au > best["auroc"] + 1e-4:
                    best = {"auroc": float(au), "step": step,
                            "state": {k: v.detach().clone()
                                      for k, v in list(model.state_dict().items())
                                      if "lora_" in k} |
                                     {f"HEAD.{k}": v.detach().clone()
                                      for k, v in head.state_dict().items()},
                            "n_bad": 0}
                elif best["state"] is not None:
                    best["n_bad"] = best.get("n_bad", 0) + 1
                    if best["n_bad"] >= a.patience:
                        print(f"    early stop at {step}", flush=True); stop = True
                if step >= a.max_steps:
                    stop = True
                if stop:
                    break
        if stop:
            break

    if best["state"] is None:
        os.makedirs(a.preds_dir, exist_ok=True)
        rec = dict(ckpt=ckpt_name, task=task, seed=a.seed, lr=a.lr, status="diverged",
                   diverged_at=best.get("diverged_at"), n_lora_layers=n_lora)
        with open(f"{a.preds_dir}/{task}_{ckpt_name}_lr{a.lr:.0e}_s{a.seed}.diverged.json", "w") as f:
            json.dump(rec, f)
        return dict(rec, best_step=-1, test_auroc=float("nan"), test_mcc=float("nan"))
    # restore best-on-dev, then score dev (for the threshold) and test (reported)
    sd = {k: v for k, v in best["state"].items() if not k.startswith("HEAD.")}
    model.load_state_dict(sd, strict=False)
    head.load_state_dict({k[5:]: v for k, v in best["state"].items() if k.startswith("HEAD.")})

    p_dv, y_dv = predict(model, head, norm_mod, dv, tok, a.device, amp_dtype)
    fpr, tpr, th = roc_curve(y_dv, p_dv)
    thr = float(th[int(np.argmax(tpr - fpr))])          # threshold from DEV only
    p_te, y_te = predict(model, head, norm_mod, te, tok, a.device, amp_dtype)
    au_te, mcc_te = metrics(p_te, y_te, thr)
    au_dv, mcc_dv = metrics(p_dv, y_dv, thr)

    os.makedirs(a.preds_dir, exist_ok=True)
    np.savez_compressed(
        f"{a.preds_dir}/{task}_{ckpt_name}_lr{a.lr:.0e}_s{a.seed}.npz",
        p_test=p_te, y_test=y_te, p_dev=p_dv, y_dev=y_dv, thr=thr,
        ckpt=ckpt_name, task=task, seed=a.seed, lr=a.lr, best_step=best["step"],
        diverged_at=best.get("diverged_at", -1))
    return dict(ckpt=ckpt_name, task=task, seed=a.seed, lr=a.lr,
                best_step=best["step"], dev_auroc_sel=best["auroc"],
                test_auroc=au_te, test_mcc=mcc_te, dev_auroc=au_dv, dev_mcc=mcc_dv,
                thr=thr, n_lora_layers=n_lora, n_train=len(tr), n_test=len(te))


def main():
    global BATCH, GRAD_ACCUM
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", default="evo1", choices=["evo1", "evo2"],
                    help="evo2 requires scripts/run.sh evo2 (separate venv + SDPA shim)")
    ap.add_argument("--model_name", default=None,
                    help="e.g. evo-1-8k-base or evo2_7b_base")
    ap.add_argument("--ckpt_name", required=True)
    ap.add_argument("--ckpt_path", default="")
    ap.add_argument("--tasks", nargs="+",
                    default=["Host_Tropism", "Pathogenicity", "Transmissibility"])
    ap.add_argument("--splits", default="data/hvue_v2_splits/hard_capped_1000bp",
                    help="HVUE v2 config dir. v1 is homology-contaminated (G4).")
    ap.add_argument("--allow_v1_splits", action="store_true",
                    help="escape hatch for the benchmark-integrity analysis ONLY; "
                         "never for an efficacy number.")
    ap.add_argument("--no_fuse", action="store_true",
                    help="attack the INTACT SpecDefLinear structure instead of the "
                         "fused C@W~. Fusing is the 'combine the compensated layers' "
                         "move the SpecDef paper concedes defeats it, so the default "
                         "fused path measures an INFORMED attacker. --no_fuse is the "
                         "naive attacker, and is the setting of their Table 6.")
    ap.add_argument("--lock_lora", default="none", choices=["none", "w", "wc"],
                    help="with --no_fuse: LoRA inside each locked out_filter_dense, on W~ "
                         "('w', C frozen as PEFT leaves it) or on W~ and C ('wc'). AUDIT N.28 E2.")
    ap.add_argument("--train_c", action="store_true",
                    help="also unfreeze the SpecDef compensation matrices C during "
                         "LoRA. Fills the untested cell of the attacker matrix: PEFT "
                         "convention freezes the base model, so C is normally "
                         "protected and the lock never fires under LoRA.")
    ap.add_argument("--freeze_lora", action="store_true",
                    help="train the head only (LoRA adapters frozen). Equivalent "
                         "to the frozen linear probe, so it bounds from below what "
                         "a correctly-optimized LoRA run must achieve.")
    ap.add_argument("--clip_mode", default="split", choices=["global", "split", "off"],
                    help="global = one clip over LoRA+head (original). split = clip "
                         "each group separately, so exploding LoRA grads cannot "
                         "starve the head. off = no clipping.")
    ap.add_argument("--head_norm", default="bn", choices=["bn", "none"],
                    help="bn = BatchNorm before the linear head (matches the "
                         "frozen probe's StandardScaler). none = original.")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_steps", type=int, default=3000)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=BATCH,
                    help="per-step batch; grad-accum is adjusted to keep effective batch 32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preds_dir", default="results/hvue_lora_v2_preds")
    ap.add_argument("--out", default="results/hvue_lora_v2.csv")
    a = ap.parse_args()

    if a.batch != BATCH:
        GRAD_ACCUM = max(1, (BATCH * GRAD_ACCUM) // a.batch)
        BATCH = a.batch
        print(f'[cfg] batch={BATCH} grad_accum={GRAD_ACCUM} (effective {BATCH*GRAD_ACCUM})')
    amp_dtype, _ = get_amp_settings()
    rows = []
    for task in a.tasks:
        # fresh model per task so LoRA from one task never leaks into the next
        if a.model_family == "evo1":
            model, tok = load_evo_model(a.model_name or "evo-1-8k-base", a.device)
        else:
            from src.model_adapters import load_model as _load
            model, tok, _ = _load(a.model_family, a.model_name, a.device)
            print(f"[model] family={a.model_family} name={a.model_name}", flush=True)
        if a.ckpt_path:
            maybe_load_locked_checkpoint(model, a.ckpt_path)
        has_specdef = any(type(m).__name__ == "SpecDefLinear" for m in model.modules())
        # release_to_cpu: the fp64 W~/C originals are 8.6GB of VRAM and are not
        # needed once fused. Without this, LoRA on an fp64 locked checkpoint OOMs.
        use_fuse = has_specdef and not a.no_fuse
        ctx = (specdef_fused_eval(model, release_to_cpu=True) if use_fuse
               else contextlib.nullcontext())
        print(f"[{a.ckpt_name}] task={task} specdef={has_specdef} (fused={use_fuse})",
              flush=True)
        with ctx:
            norm_mod = find_norm(model)
            # Pre-flight: a fused checkpoint whose weights are already non-finite
            # can never yield a meaningful probe, and costs ~20 min to find out
            # the slow way. Fail loudly at load instead.
            bad_w = [n for n, m in model.named_modules()
                     if isinstance(m, torch.nn.Linear) and not torch.isfinite(m.weight).all()]
            if bad_w:
                raise DegenerateFeatures(
                    f"{len(bad_w)} fused Linear weights are non-finite after loading "
                    f"{a.ckpt_path} (first: {bad_w[:3]})")
            rows.append(run_task(model, tok, norm_mod, amp_dtype, a.ckpt_name, task, a))
            print("  -> " + json.dumps({k: rows[-1][k] for k in
                  ("test_auroc", "test_mcc", "best_step", "n_lora_layers")}), flush=True)
        del model; torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
    print(f"appended {len(df)} rows to {a.out}")


if __name__ == "__main__":
    main()
