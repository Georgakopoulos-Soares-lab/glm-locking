"""AUDIT N.95 T4 (pre-registered 2026-11-09 11:59): does the Methods convergence argument describe our canonicalisation?

Same lock (every valid diagonal symmetry at alpha=2^32, groups A-D) and helpers as chained_lock_n92.py. Steps A, B and
D set every member of a channel to the same norm, which is the exact coordinate minimiser of the total squared norm of
the rescaled weights. Step C (post_norm scale vs the l1 and l2 columns) in N.92 balances the scale against the
GEOMETRIC mean of the two column norms ("geo"); the exact minimiser ("rss") is t = 0.25*log2((|c1|^2+|c2|^2)/g^2).

  --variant rss_rounded    exact step C, exponents rounded with floor(x+0.5) as in N.92; bf16 model as loaded; F1 and
                           F2 as N.92 (F2 = canonical(locked) and canonical(original) torch.equal in every tensor).
  --variant rss_unrounded  exact step C, continuous exponents, every parameter promoted to float64 (exact); swept until
  --variant geo_unrounded  the largest |exponent change| < 1e-9 or 2,000 sweeps (or 3 h); reports per tensor
                           max|canonical(locked) - canonical(original)| / max|canonical(original)|.
Writes results/canon_variants_n95_<variant>.json.

    bash scripts/run.sh evo2 scripts/diag/canon_variants_n95.py --variant rss_rounded
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import load_sequences, build_fixed_eval_batches, get_amp_settings
from scripts.diag.channel_layout import pairs, scale_column, scale_factor, log2_norms
from scripts.diag.hidden_lock import load, window_losses
from scripts.diag.chained_lock_n92 import grp_B, grp_C, grp_D, lock, snap, restore


@torch.no_grad()
def sweep(model, c_step, rnd):
    R = (lambda x: torch.floor(x + 0.5)) if rnd else (lambda x: x)
    n = {"A": 0, "B": 0, "C": 0, "D": 0}; mx = 0.0

    def multi(L):
        ok = torch.isfinite(L).all(0)
        r = R(L.mean(0, keepdim=True) - L)
        r[-1] = -r[:-1].sum(0)
        r[:, ~ok] = 0
        return r

    for p in pairs(model, "evo2"):                                    # A
        r = multi(log2_norms(p))
        if r.abs().sum() == 0: continue
        s = torch.pow(2.0, r)
        scale_column(p.W, s[0].to(p.W.dtype))
        for f, si in zip(p.factors, s[1:]): scale_factor(f, si)
        n["A"] += int((r != 0).any(0).sum()); mx = max(mx, float(r.abs().max()))
    for _, g, W in grp_B(model):                                      # B
        r = multi(torch.stack([g.double().abs().log2(), W.double().norm(dim=0).log2()]))
        if r.abs().sum() == 0: continue
        g.mul_(torch.pow(2.0, r[0]).to(g.dtype)); W.mul_(torch.pow(2.0, r[1]).to(W.dtype)[None, :])
        n["B"] += int((r != 0).any(0).sum()); mx = max(mx, float(r.abs().max()))
    for _, g, W1, W2 in grp_C(model):                                 # C
        Lg = g.double().abs().log2()
        n1, n2 = W1.double().norm(dim=0), W2.double().norm(dim=0)
        if c_step == "geo":
            t = 0.5 * (0.5 * (n1.log2() + n2.log2()) - Lg)
        else:
            t = 0.25 * ((n1 ** 2 + n2 ** 2).log2() - 2 * Lg)
        t = R(t)
        t[~torch.isfinite(t)] = 0
        if t.abs().sum() == 0: continue
        g.mul_(torch.pow(2.0, t).to(g.dtype))
        W1.mul_(torch.pow(2.0, -t).to(W1.dtype)[None, :]); W2.mul_(torch.pow(2.0, -t).to(W2.dtype)[None, :])
        n["C"] += int((t != 0).sum()); mx = max(mx, float(t.abs().max()))
    for _, W3, rows in grp_D(model):                                  # D
        r = multi(torch.stack([W3.double().norm(dim=0).log2()] + [Rw.double().norm(dim=1).log2() for Rw in rows]))
        if r.abs().sum() == 0: continue
        W3.mul_(torch.pow(2.0, r[0]).to(W3.dtype)[None, :])
        for Rw, ri in zip(rows, r[1:]): Rw.mul_(torch.pow(2.0, ri).to(Rw.dtype)[:, None])
        n["D"] += int((r != 0).any(0).sum()); mx = max(mx, float(r.abs().max()))
    return n, mx


def canonicalize(model, c_step, rnd, max_sweeps, tol, t_limit):
    hist, t0 = [], time.time()
    for i in range(max_sweeps):
        n, mx = sweep(model, c_step, rnd)
        hist.append(dict(changes=n, max_abs_exponent=mx))
        done = (sum(n.values()) == 0) if rnd else (mx < tol)
        if done:
            return dict(converged=True, sweeps=i + 1, history=hist if len(hist) <= 50 else hist[:20] + hist[-20:])
        if time.time() - t0 > t_limit:
            break
    return dict(converged=False, sweeps=len(hist), history=hist[:20] + hist[-20:])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["rss_rounded", "rss_unrounded", "geo_unrounded"])
    ap.add_argument("--alpha_exp", type=int, default=32)
    a = ap.parse_args()
    c_step, rnd = a.variant.split("_")[0], a.variant.endswith("_rounded")
    t0 = time.time()
    model, tok = load("evo2")
    out = {"variant": a.variant, "c_step": c_step, "rounded": rnd, "alpha_exp": a.alpha_exp,
           "dtypes_loaded": sorted({str(p.dtype) for p in model.parameters()})}
    orig = snap(model)
    if rnd:
        amp, _ = get_amp_settings()
        batches, _ = build_fixed_eval_batches(tok, load_sequences("data/attack_heldout.fasta", 1024), 16, 1, 1024,
                                              "cuda", seed=1234)
        lw = window_losses(model, batches, amp)
        out["canon_original"] = canonicalize(model, c_step, True, 100, 0, 1e9)
        co = snap(model); lw_co = window_losses(model, batches, amp)
        restore(model, orig); lock(model, a.alpha_exp)
        lwl = window_losses(model, batches, amp)
        out["canon_locked"] = canonicalize(model, c_step, True, 100, 0, 1e9)
        cl = snap(model); lw_cl = window_losses(model, batches, amp)
        diff = [k for k in co if not torch.equal(co[k], cl[k])]
        out.update(F2_identical=not diff, F2_n_differing=len(diff), F2_differing_tensors=diff[:50],
                   monitor_loss_original=sum(lw) / len(lw), monitor_loss_locked=sum(lwl) / len(lwl),
                   monitor_loss_canonical_original=sum(lw_co) / len(lw_co),
                   monitor_loss_canonical_locked=sum(lw_cl) / len(lw_cl),
                   F1_max_window_loss_diff_nats=max(abs(x - y) for x, y in zip(lw, lwl)),
                   canon_vs_original_max_window_diff_nats=max(abs(x - y) for x, y in zip(lw, lw_co)))
        print(f"[{a.variant}] F2 identical {out['F2_identical']} ({len(diff)} differ); sweeps orig "
              f"{out['canon_original']['sweeps']} locked {out['canon_locked']['sweeps']}; monitor nats orig "
              f"{out['monitor_loss_original']:.6f} canon(orig) {out['monitor_loss_canonical_original']:.6f} "
              f"canon(locked) {out['monitor_loss_canonical_locked']:.6f} ({time.time() - t0:.0f}s)", flush=True)
    else:
        for p in model.parameters():
            p.data = p.data.double()
        out["canon_original"] = canonicalize(model, c_step, False, 2000, 1e-9, 3 * 3600)
        co = snap(model)
        print(f"[{a.variant}] original: converged {out['canon_original']['converged']} in "
              f"{out['canon_original']['sweeps']} sweeps ({time.time() - t0:.0f}s)", flush=True)
        restore(model, orig); lock(model, a.alpha_exp)
        out["canon_locked"] = canonicalize(model, c_step, False, 2000, 1e-9, 3 * 3600)
        rel = {}
        for k, p in model.named_parameters():
            x = co[k].to(p.device)
            if torch.equal(x, p.data): continue
            rel[k] = float((p.data - x).abs().max() / x.abs().max().clamp_min(1e-300))
        out["n_tensors_differing"] = len(rel)
        out["max_rel_diff"] = max(rel.values()) if rel else 0.0
        out["worst_tensors"] = dict(sorted(rel.items(), key=lambda kv: -kv[1])[:20])
        print(f"[{a.variant}] locked: converged {out['canon_locked']['converged']} in {out['canon_locked']['sweeps']} "
              f"sweeps; {len(rel)} tensors differ, max rel diff {out['max_rel_diff']:.3g} ({time.time() - t0:.0f}s)",
              flush=True)
    json.dump(out, open(f"results/canon_variants_n95_{a.variant}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
