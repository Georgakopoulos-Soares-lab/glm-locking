"""Per-token deviation of a released locked model from pretrained (AUDIT N.76, M1; no training).

Same loading and windows as the E12 held-out evaluation (scripts/diag/heldout_ppl.py): network upcast to fp32 storage,
the lock loaded unfused (SpecDefLinear pair in its stored dtype) or as a rescaled state dict (compensation-free lock),
every forward under bf16 autocast; the 256 held-out windows (seq 1024, seed 2026).

One process = one model family + one lock. Passes, in order, on the same model object:
  pre1, pre2   pretrained, twice (pre2 - pre1 is the run-to-run floor of this measurement)
  lock         the released locked model, as released
  fused        (SpecDef only, --fuse) C @ W~ computed in float64, stored in the network dtype (fp32), as an
               informed attacker would merge it (the merge is timed: fuse_secs); then the same windows
Per comparison X vs pre1, over all 256 x 1023 predicted tokens:
  d_t = log p_X(x_t) - log p_pre1(x_t) (nats);  max |d_t| (primary), mean |d_t|, 99.9th percentile |d_t|;
  TV_t = 0.5 * sum_v |p_X(v) - p_pre1(v)| over the full vocabulary; max TV_t;
  mean NLL in bits/base for X and pre1 (should reproduce the E12 rows).
Appends one JSON row per comparison to --out.

    bash scripts/run.sh evo2 scripts/diag/per_token_dev.py --model_family evo2 --ckpt <lock.pt> --tag evo2_specdef_a1e5 --fuse
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import load_sequences, build_fixed_eval_batches, get_amp_settings, maybe_load_locked_checkpoint
from scripts.diag.heldout_ppl import load


@torch.no_grad()
def logprobs(model, batches, amp_dtype):
    model.eval()
    lp, tgt = [], []
    for b in batches:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            o = model(b)
            logits = o[0] if isinstance(o, (tuple, list)) else o
        lp.append(torch.log_softmax(logits[0, :-1].float(), dim=-1))   # [1023, V], fp32
        tgt.append(b[0, 1:])
    return torch.stack(lp), torch.stack(tgt)   # [W, 1023, V], [W, 1023]


def compare(name, lpX, lpR, tgt):
    gX = lpX.gather(-1, tgt[..., None])[..., 0]
    gR = lpR.gather(-1, tgt[..., None])[..., 0]
    d = (gX - gR).abs().flatten()
    tv = torch.stack([0.5 * (lpX[w].exp() - lpR[w].exp()).abs().sum(-1) for w in range(lpX.shape[0])]).flatten()
    i = int(d.argmax())
    return dict(comparison=name, n_tokens=int(d.numel()),
                max_abs_dlogp=float(d.max()), argmax_window=i // tgt.shape[1], argmax_pos=i % tgt.shape[1],
                mean_abs_dlogp=float(d.mean()), p999_abs_dlogp=float(torch.quantile(d.double(), 0.999)),
                max_tv=float(tv.max()), mean_tv=float(tv.mean()),
                bpb_X=float(-gX.mean()) / math.log(2), bpb_ref=float(-gR.mean()) / math.log(2))


@torch.no_grad()
def fuse_fp32(model):
    from scripts.lock_specdef import _find_specdef_layers, _set_nested
    import torch.nn as nn
    n = 0
    for idx, pattern, w in _find_specdef_layers(model):
        W = (w.comp.weight.data.double() @ w.linear.weight.data.double())
        dt = next(p.dtype for p in model.parameters() if p.dtype in (torch.float32, torch.bfloat16))
        lin = nn.Linear(W.shape[1], W.shape[0], bias=w.bias is not None, dtype=dt, device=W.device)
        lin.weight.data = W.to(dt)
        if w.bias is not None:
            lin.bias.data = w.bias.data.to(dt)
        _set_nested(model.blocks[idx], pattern, lin); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", required=True, choices=["evo1", "evo2"])
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--out", default="results/per_token_dev.jsonl")
    a = ap.parse_args()
    if a.model_name is None:
        a.model_name = "evo2_7b_base" if a.model_family == "evo2" else "evo-1-8k-base"
    t0 = time.time()
    amp_dtype, _ = get_amp_settings()
    ckpt, a.ckpt = a.ckpt, "NONE"
    model, tok = load(a)                       # pretrained, network fp32
    seqs = load_sequences("data/attack_heldout.fasta", 1024)
    batches, coords = build_fixed_eval_batches(tok, seqs, 256, 1, 1024, "cuda", seed=2026)
    lp1, tgt = logprobs(model, batches, amp_dtype)
    lp2, _ = logprobs(model, batches, amp_dtype)
    rows = [compare("pre2 vs pre1", lp2, lp1, tgt)]
    del lp2
    maybe_load_locked_checkpoint(model, ckpt)
    model.cuda()
    n_sd = sum(type(m).__name__ == "SpecDefLinear" for m in model.modules())
    lpL, _ = logprobs(model, batches, amp_dtype)
    rows.append(compare("lock vs pre1", lpL, lp1, tgt))
    del lpL
    if a.fuse and n_sd:
        torch.cuda.synchronize(); tf = time.time()
        nf = fuse_fp32(model)
        torch.cuda.synchronize(); tf = time.time() - tf
        lpF, _ = logprobs(model, batches, amp_dtype)
        r = compare("fused (f64 product, fp32 storage) vs pre1", lpF, lp1, tgt); r["n_fused"] = nf
        r["fuse_secs"] = round(tf, 3)   # one-time cost of the fusion attack (GPU, all locked layers)
        rows.append(r)
    with open(a.out, "a") as f:
        for r in rows:
            r.update(tag=a.tag, family=a.model_family, ckpt=ckpt, n_specdef_layers=n_sd, windows=256, seed=2026,
                     secs=round(time.time() - t0))
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
