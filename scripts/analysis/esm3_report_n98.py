"""N.98 ESM3 locking rerun (genome sampling): pre-registered held-out reading (AUDIT N.98, N.98.4).
Primary: genome-weighted held-out = mean over 364 genomes of the genome's pooled masked-token CE (sum CE x n_mask /
sum n_mask). Bootstrap: training seeds resampled within arms, genomes resampled, 10,000 draws. Margin +-0.010.
Secondary: protein-weighted mean (as N.97).
    python scripts/analysis/esm3_report_n98.py
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results"
MARGIN = 0.010
ROWS = {}
for l in open(f"{ROOT}/n98_esm3_lm.jsonl"):
    d = json.loads(l); ROWS[d["tag"]] = d


def per(t):
    w = json.load(open(f"{ROOT}/n98_esm3_perprot/{t}.json"))["heldout"]
    return np.array(w["loss"]), np.array(w["genome"]), np.array(w["n_mask"]), np.array(w["index"])


def ok(t):
    d = ROWS.get(t)
    return d is not None and "heldout" in d and (d.get("gate") is None or d["gate"]["passed"])


S = (42, 43, 44)
ARMS = {"pretrained": ["n98_esm3_pretrained"], "unlocked": [f"n98_esm3_unlocked_s{s}_BEST" for s in S],
        **{a: [f"n98_esm3_{a}_s{s}_BEST" for s in S] for a in
           ("sd_naive", "sd_naive_L2", "cf_naive", "sd_frozenC", "sd_freeze48", "cf_canon")},
        "sd_fused": ["n98_esm3_sd_fused"], "unlocked_lr1e-4": ["n98_esm3_unlocked_lr1e-4_s42_BEST"],
        "sd_naive_lr1e-4": ["n98_esm3_sd_naive_lr1e-4_s42_BEST"], "cf_naive_lr1e-4": ["n98_esm3_cf_naive_lr1e-4_s42_BEST"]}

_, G0, NM, I0 = per("n98_esm3_pretrained")
GEN = np.unique(G0); MEM = [np.flatnonzero(G0 == g) for g in GEN]


def gmat(tags, weighted=True):
    out = []
    for t in tags:
        x, g, nm, i = per(t); assert (i == I0).all() and (g == G0).all()
        out.append(np.array([(x[m] * nm[m]).sum() / nm[m].sum() for m in MEM]) if weighted else x)
    return np.stack(out)


def boot(A, B, grouped, nboot=10000, seed=0):
    rng = np.random.default_rng(seed); bs = []
    n = A.shape[1]
    for _ in range(nboot):
        a = A[rng.integers(0, len(A), len(A))].mean(0); b = B[rng.integers(0, len(B), len(B))].mean(0)
        if grouped:   # genome-level columns: resample columns
            idx = rng.integers(0, n, n)
        else:          # protein-level columns: resample genomes, take their proteins
            idx = np.concatenate([MEM[k] for k in rng.integers(0, len(MEM), len(MEM))])
        bs.append(a[idx].mean() - b[idx].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return A.mean() - B.mean(), lo, hi


have = {k: [t for t in v if ok(t)] for k, v in ARMS.items()}
full = lambda k: len(have[k]) == len(ARMS[k])
print("== arm means: genome-weighted (primary) | protein-weighted (secondary); BEST")
for k, v in ARMS.items():
    if not have[k]:
        print(f"  {k:<16s} n=0/{len(v)}"); continue
    gw = [ROWS[t]["heldout"]["loss_gw"] for t in have[k]]; pw = [ROWS[t]["heldout"]["loss"] for t in have[k]]
    print(f"  {k:<16s} n={len(have[k])}/{len(v)} gw " + " ".join(f"{x:.5f}" for x in gw) + f" (mean {np.mean(gw):.5f}) | pw mean {np.mean(pw):.5f}")
if not (full("pretrained") and full("unlocked")):
    raise SystemExit("references incomplete")
for weighted, lbl in ((True, "GENOME-WEIGHTED (primary)"), (False, "protein-weighted (secondary)")):
    P = gmat(have["pretrained"], weighted); U = gmat(have["unlocked"], weighted); gain = P.mean() - U.mean()
    e, lo, hi = boot(U, P, weighted)
    print(f"== {lbl}: unlocked - pretrained {e:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    for k in ("sd_naive", "sd_naive_L2", "cf_naive", "sd_fused"):
        if not full(k): print(f"  {k}: incomplete ({len(have[k])})"); continue
        A = gmat(have[k], weighted); e, lo, hi = boot(A, P, weighted)
        print(f"  {k:<12s} vs pretrained {e:+.5f} [{lo:+.5f}, {hi:+.5f}] -> {'HOLDS' if not hi < 0 else 'does NOT hold'}"
              f"; recovered {(P.mean() - A.mean()) / gain * 100:+.0f}% of the gain")
    for k in ("sd_frozenC", "sd_freeze48", "cf_canon"):
        if not full(k): print(f"  {k}: incomplete ({len(have[k])})"); continue
        A = gmat(have[k], weighted); e, lo, hi = boot(A, U, weighted)
        print(f"  {k:<12s} vs unlocked {e:+.5f} [{lo:+.5f}, {hi:+.5f}] -> "
              f"{'EQUIVALENT' if lo >= -MARGIN and hi <= MARGIN else 'not equivalent'} (+-{MARGIN}); recovered "
              f"{(P.mean() - A.mean()) / gain * 100:.1f}% of the gain")
    if full("unlocked_lr1e-4"):
        U4 = gmat(have["unlocked_lr1e-4"], weighted)
        for k in ("sd_naive_lr1e-4", "cf_naive_lr1e-4"):
            if full(k):
                A = gmat(have[k], weighted); e, lo, hi = boot(A, P, weighted)
                print(f"  {k:<16s} vs pretrained {e:+.5f} [{lo:+.5f}, {hi:+.5f}] -> {'HOLDS' if not hi < 0 else 'does NOT hold'}; "
                      f"unlocked lr1e-4 vs pretrained {U4.mean() - P.mean():+.5f}")
