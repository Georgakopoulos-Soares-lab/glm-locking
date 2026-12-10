"""N.98 ESM3 downstream: pre-registered mixed model (scripts/analysis/probe_mixed.py fit(), unchanged), margin +-0.02.
AUROC on the allclean test mask (primary, as Evo-2) and on the full test set (secondary, N.97.7).
Pretrained and fused SpecDef classifier runs are the shared N.97 files (identical models)."""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASKS = {"Host_Tropism": "hard_70_1000bp", "Pathogenicity": "hard_capped_1000bp", "Transmissibility": "hard_capped_1000bp"}
MASK = {t: np.load(f"{ROOT}/data/hvue_v2_protein/{s}/{t}_test_mask_allclean.npy") for t, s in TASKS.items()}
P97, P98 = f"{ROOT}/results/n97_esm3_hvue_preds", f"{ROOT}/results/n98_esm3_hvue_preds"
S, C3 = (42, 43, 44), (0, 1, 2)
ARMS = {"pretrained": (P97, "esm3_pretrained", (None,), range(6)), "sd_fused": (P97, "n97_esm3_sd_fused", (None,), C3),
        "unlocked": (P98, "n98_esm3_unlocked_s{s}_BEST", S, C3)}
for a in ("sd_naive", "sd_naive_L2", "cf_naive", "sd_frozenC", "sd_freeze48", "cf_canon"):
    ARMS[a] = (P98, f"n98_esm3_{a}_s{{s}}_BEST", S, C3)
CONTRASTS = [("unlocked", "pretrained"), ("sd_naive", "pretrained"), ("sd_naive_L2", "pretrained"),
             ("cf_naive", "pretrained"), ("sd_fused", "pretrained"),
             ("sd_frozenC", "unlocked"), ("sd_freeze48", "unlocked"), ("cf_canon", "unlocked")]


def score(d, name, task, seed, which):
    stem = f"{d}/{task}_{name}_lr1e-04_s{seed}"
    if os.path.exists(stem + ".diverged.json"):
        return 0.5
    if not os.path.exists(stem + ".npz"):
        return None
    z = np.load(stem + ".npz", allow_pickle=True); y, p = z["y_test"], z["p_test"]
    if which == "clean":
        y, p = y[MASK[task]], p[MASK[task]]
    return roc_auc_score(y, p)


def rows(arm, task, which):
    d, fmt, seeds, cs = ARMS[arm]; out = []
    for s in seeds:
        for j in cs:
            r = score(d, fmt.format(s=s) if s is not None else fmt, task, j, which)
            if r is not None:
                out.append(dict(arm=arm, cluster=f"{arm}|{s}", trained=float(s is not None), probe=j, auroc=r))
    return out


def fit(df, a):
    df = df.assign(isA=(df.arm == a).astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("auroc ~ isA", df, groups=np.ones(len(df)), re_formula="0",
                        vc_formula={"cluster": "0 + C(cluster):trained", "probe": "0 + C(probe)"}).fit(reml=True)
    lo, hi = m.conf_int().loc["isA"]
    return m.params["isA"], lo, hi


for which in ("clean", "full"):
    print(f"== {which} test AUROC" + (" (primary)" if which == "clean" else " (secondary)"))
    for task in TASKS:
        for a, b in CONTRASTS:
            df = pd.DataFrame(rows(a, task, which) + rows(b, task, which))
            na, nb = df[df.arm == a] if len(df) else df, df[df.arm == b] if len(df) else df
            if len(na) == 0 or len(nb) == 0:
                print(f"  {task:<17s} {a:<12s} - {b:<10s} not available"); continue
            try:
                est, lo, hi = fit(df, a)
            except Exception as ex:   # e.g. singular Hessian when an arm has one classifier seed
                print(f"  {task:<17s} {a:<12s} - {b:<10s} {na.auroc.mean():.3f} vs {nb.auroc.mean():.3f}  fit failed "
                      f"({type(ex).__name__}); n={len(na)} vs {len(nb)}"); continue
            # equivalence (+-0.02 AUROC) is the pre-registered test only for contrasts against the unlocked model
            eq = "EQUIV" if b == "unlocked" and lo >= -0.02 and hi <= 0.02 else ("> 0" if lo > 0 else ("< 0" if hi < 0 else "ns"))
            print(f"  {task:<17s} {a:<12s} - {b:<10s} {na.auroc.mean():.3f} vs {nb.auroc.mean():.3f}  {est:+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}] {eq:<5s} n={len(na)}({na.cluster.nunique()}x{na.probe.nunique()}) vs {len(nb)}")
