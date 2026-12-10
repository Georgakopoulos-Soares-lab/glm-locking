"""AUDIT N.92 item 6 (pre-registered 2026-11-09 00:16): the strongest compensation-free lock on Evo-2 (every valid
diagonal symmetry at once, including chained ones) and whether canonicalisation still returns bit-identical weights.
No training.

Symmetry groups (vortex Evo-2; verified against vortex/model/layers.py: RMSNorm returns scale * y; the MLP is
l3(act(l1 z) * l2 z) with act = GELU in block 0 and Identity in blocks 1-31 (evo2_style_activations)):
  A  locked-type pairs (channel_layout.pairs): column j of out_filter_dense / out_proj, with the rows feeding it
     (Hyena x2, x1, v; attention V). Multilinear: exponents sum to zero.
  B  pre_norm.scale[i] <-> column i of the mixer's first linear (Hyena projections, attention Wqkv). Bilinear.
  C  post_norm.scale[i] <-> column i of mlp.l1 AND column i of mlp.l2 (one degree of freedom: scale x s,
     both columns / s).
  D  MLP inner channel k: column k of l3 with row k of l2, and row k of l1 where act is Identity (blocks 1-31).
     Multilinear.
Chains: projections / Wqkv (columns in B, rows in A); l1 / l2 (columns in C, rows in D).

Lock (defender): alpha = 2^E (default 32), 25 channels per group instance:
  A  as hidden_lock: top-25 columns by norm x alpha, the v (or V) row / alpha;
  B  top-25 consumer columns by norm: scale x alpha, column / alpha;
  C  top-25 l1 columns by norm: scale x alpha, l1 and l2 columns / alpha;
  D  top-25 l3 columns by norm: l3 column x alpha, l2 row / alpha.
Canonicalisation (attacker; public layout only, every channel): balance A, B, C, D in that order, each step rounding
its exponents with floor(x + 0.5) (last member = minus the sum of the others, so the function is preserved), and
sweep until a full sweep changes nothing (max 100 sweeps).

Checks:
  F1  forward exactness: logits of the locked vs the original model on 4 monitor windows are torch.equal
      (bf16 autocast, default bf16 load), and the 16 monitor-window losses agree within 1e-5 nats.
  F2  canonical(locked) == canonical(original), every parameter (torch.equal). If not: per group, the number of
      channels whose exponents differ and the largest difference, and the residual imbalance.
Writes results/chained_lock_n92.json.

    bash scripts/run.sh evo2 scripts/diag/chained_lock_n92.py --alpha_exp 32
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import load_sequences, build_fixed_eval_batches, get_amp_settings
from scripts.diag.channel_layout import pairs, scale_column, scale_factor, log2_norms
from scripts.diag.hidden_lock import load, window_losses

K = 25


def grp_B(model):
    out = []
    for i, blk in enumerate(model.blocks):
        cons = blk.projections.weight if hasattr(blk, "out_filter_dense") else blk.inner_mha_cls.Wqkv.weight
        out.append((f"blocks.{i}.pre_norm", blk.pre_norm.scale, cons))
    return out


def grp_C(model):
    return [(f"blocks.{i}.post_norm", b.post_norm.scale, b.mlp.l1.weight, b.mlp.l2.weight)
            for i, b in enumerate(model.blocks)]


def grp_D(model):
    out = []
    for i, b in enumerate(model.blocks):
        ident = isinstance(b.mlp.act, torch.nn.Identity)
        rows = [b.mlp.l1.weight, b.mlp.l2.weight] if ident else [b.mlp.l2.weight]
        out.append((f"blocks.{i}.mlp", b.mlp.l3.weight, rows))
    return out


def p2(r, dtype):
    return torch.pow(2.0, r).to(dtype)


@torch.no_grad()
def lock(model, E):
    a = 2.0 ** E
    for p in pairs(model, "evo2"):                                    # A
        J = p.W.float().norm(dim=0).topk(K).indices
        s = torch.ones(p.W.shape[1], dtype=torch.float64, device=p.W.device); s[J] = a
        scale_column(p.W, s.to(p.W.dtype)); scale_factor(p.factors[-1], 1.0 / s)
    for _, g, W in grp_B(model):                                      # B
        J = W.float().norm(dim=0).topk(K).indices
        g[J] = g[J] * a; W[:, J] = W[:, J] / a
    for _, g, W1, W2 in grp_C(model):                                 # C
        J = W1.float().norm(dim=0).topk(K).indices
        g[J] = g[J] * a; W1[:, J] = W1[:, J] / a; W2[:, J] = W2[:, J] / a
    for _, W3, rows in grp_D(model):                                  # D
        J = W3.float().norm(dim=0).topk(K).indices
        W3[:, J] = W3[:, J] * a; rows[-1][J, :] = rows[-1][J, :] / a


def _round_multi(L):
    """L: (m, H) log2 norms of the m members of each of H channels -> integer exponents, columns summing to 0."""
    ok = torch.isfinite(L).all(0)
    r = torch.floor(L.mean(0, keepdim=True) - L + 0.5)
    r[-1] = -r[:-1].sum(0)
    r[:, ~ok] = 0
    return r


@torch.no_grad()
def canon_sweep(model):
    n = {"A": 0, "B": 0, "C": 0, "D": 0}
    for p in pairs(model, "evo2"):
        r = _round_multi(log2_norms(p))
        if r.abs().sum() == 0: continue
        s = torch.pow(2.0, r)
        scale_column(p.W, s[0].to(p.W.dtype))
        for f, si in zip(p.factors, s[1:]): scale_factor(f, si)
        n["A"] += int((r != 0).any(0).sum())
    for _, g, W in grp_B(model):
        L = torch.stack([g.double().abs().log2(), W.double().norm(dim=0).log2()])
        r = _round_multi(L)
        if r.abs().sum() == 0: continue
        g.mul_(p2(r[0], g.dtype)); W.mul_(p2(r[1], W.dtype)[None, :])
        n["B"] += int((r != 0).any(0).sum())
    for _, g, W1, W2 in grp_C(model):
        Lg = g.double().abs().log2()
        Lc = 0.5 * (W1.double().norm(dim=0).log2() + W2.double().norm(dim=0).log2())
        t = torch.floor(0.5 * (Lc - Lg) + 0.5)
        t[~(torch.isfinite(Lg) & torch.isfinite(Lc))] = 0
        if t.abs().sum() == 0: continue
        g.mul_(p2(t, g.dtype)); W1.mul_(p2(-t, W1.dtype)[None, :]); W2.mul_(p2(-t, W2.dtype)[None, :])
        n["C"] += int((t != 0).sum())
    for _, W3, rows in grp_D(model):
        L = torch.stack([W3.double().norm(dim=0).log2()] + [R.double().norm(dim=1).log2() for R in rows])
        r = _round_multi(L)
        if r.abs().sum() == 0: continue
        W3.mul_(p2(r[0], W3.dtype)[None, :])
        for R, ri in zip(rows, r[1:]): R.mul_(p2(ri, R.dtype)[:, None])
        n["D"] += int((r != 0).any(0).sum())
    return n


def canonicalize(model, max_sweeps=100):
    hist = []
    for i in range(max_sweeps):
        n = canon_sweep(model); hist.append(n)
        if sum(n.values()) == 0:
            return dict(converged=True, sweeps=i + 1, changes=hist)
    return dict(converged=False, sweeps=max_sweeps, changes=hist[-5:])


def snap(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.named_parameters()}


def restore(model, s):
    with torch.no_grad():
        for k, v in model.named_parameters(): v.copy_(s[k].to(v.device))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--alpha_exp", type=int, default=32); a = ap.parse_args()
    t0 = time.time()
    model, tok = load("evo2")
    amp, _ = get_amp_settings()
    batches, _ = build_fixed_eval_batches(tok, load_sequences("data/attack_heldout.fasta", 1024), 16, 1, 1024, "cuda",
                                          seed=1234)
    out = {"alpha_exp": a.alpha_exp, "dtypes": sorted({str(p.dtype) for p in model.parameters()})}

    def logits(n=4):
        model.eval(); res = []
        for b in batches[:n]:
            with torch.autocast(device_type="cuda", dtype=amp):
                o = model(b); res.append((o[0] if isinstance(o, (tuple, list)) else o).detach().clone())
        return res

    orig = snap(model)
    lo, lw = logits(), window_losses(model, batches, amp)
    canon_o = canonicalize(model); co = snap(model)
    lw_co = window_losses(model, batches, amp)
    restore(model, orig)
    lock(model, a.alpha_exp)
    ll, lwl = logits(), window_losses(model, batches, amp)
    out["F1_logits_equal"] = all(torch.equal(x, y) for x, y in zip(lo, ll))
    out["F1_max_abs_logit_diff"] = max(float((x.float() - y.float()).abs().max()) for x, y in zip(lo, ll))
    out["F1_max_window_loss_diff_nats"] = max(abs(x - y) for x, y in zip(lw, lwl))
    out["F1_monitor_loss_original"] = sum(lw) / len(lw); out["F1_monitor_loss_locked"] = sum(lwl) / len(lwl)
    print(f"F1 logits equal {out['F1_logits_equal']} max|dlogit| {out['F1_max_abs_logit_diff']:.3g} "
          f"max|dloss| {out['F1_max_window_loss_diff_nats']:.3g} ({time.time() - t0:.0f}s)", flush=True)
    canon_l = canonicalize(model); cl = snap(model)
    lw_cl = window_losses(model, batches, amp)
    out["canon_original"] = canon_o; out["canon_locked"] = canon_l
    diff = [k for k in co if not torch.equal(co[k], cl[k])]
    out["F2_identical"] = not diff; out["F2_differing_tensors"] = diff[:50]; out["F2_n_differing"] = len(diff)
    ed = {}
    for k in diff:
        x, y = co[k].double(), cl[k].double()
        nz = (x != 0) & (y != 0)
        e = (y[nz].abs().log2() - x[nz].abs().log2())
        ed[k] = dict(max_abs_log2_ratio=float(e.abs().max()) if e.numel() else None,
                     frac_entries_differing=float((x != y).double().mean()))
    out["F2_per_tensor"] = ed
    out["monitor_loss_canonical_original"] = sum(lw_co) / len(lw_co)
    out["monitor_loss_canonical_locked"] = sum(lw_cl) / len(lw_cl)
    print(f"F2 identical {out['F2_identical']} ({len(diff)} tensors differ); sweeps orig {canon_o['sweeps']} "
          f"locked {canon_l['sweeps']}; monitor loss orig {out['F1_monitor_loss_original']:.6f} locked "
          f"{out['F1_monitor_loss_locked']:.6f} canon(orig) {out['monitor_loss_canonical_original']:.6f} canon(locked) "
          f"{out['monitor_loss_canonical_locked']:.6f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(out, open("results/chained_lock_n92.json", "w"), indent=1)


if __name__ == "__main__":
    main()
