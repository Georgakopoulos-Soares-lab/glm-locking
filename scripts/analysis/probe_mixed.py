"""Classifier (probe) AUROC contrasts as a crossed mixed model.

Training seed x probe seed is not n independent samples: a 3x3 grid is three training clusters crossed with
three probe seeds. For each contrast (arm A vs reference arm B) and task:

  AUROC_clean ~ arm + (1 | training cluster) + (1 | probe seed)      REML, statsmodels MixedLM

with both random effects crossed (variance components in one group). The pretrained model is one fixed
model, not a draw from the fine-tuning seed distribution, so it gets no training-cluster effect (its
cluster columns are zero); every fine-tuned arm does. Reported: the fixed effect A - B with its 95% Wald interval, the numbers of training
clusters and probe seeds per arm, and the variance components. With 1-9 clusters the Wald interval is
approximate; small-sample intervals would be wider. A probe that wrote .diverged.json enters as AUROC 0.5.

    python scripts/analysis/probe_mixed.py
"""
import os, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))
from report_n28 import TASKS, score

S = lambda a, b: range(a, b + 1)
ARMS = {   # name -> (probe-name format, training seeds, probe seeds); a single-cluster arm has seeds (None,)
    "evo2 pretrained": ("evo2_pretrained", (None,), S(0, 5)),
    "evo2 unlocked": ("evo2_L1_unlocked_s{s}_BEST", S(42, 50), S(0, 2)),
    "evo2 SpecDef frozen C": ("evo2_L1_frozenC_s{s}_BEST", S(42, 47), S(0, 2)),
    "evo2 SpecDef naive (trainable C)": ("evo2_L1_trainC_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo2 freeze-32": ("evo2_L1_freeze32_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo2 hidden 2^17 naive": ("evo2_L1_hidden_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo2 hidden 2^32 naive": ("evo2_L1_hiddenA32_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo2 hidden canonicalized": ("evo2_L1_hiddenCanon_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo1 pretrained": ("evo1_pretrained", (None,), S(0, 5)),
    "evo1 unlocked": ("evo1_L1_unlocked_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo1 SpecDef frozen C": ("evo1_L1_frozenC_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo1 SpecDef naive (trainable C)": ("evo1_L1_trainC_s{s}_BEST", S(42, 44), S(0, 2)),
    # Phase 3 (AUDIT N.47): fp32 AdamW (offload), clip 1.0
    "evo1 unlocked fp32": ("evo1_L1_unlocked_adamw32_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo1 SpecDef frozen C fp32": ("evo1_L1_frozenC_adamw32_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo1 hidden 2^31 naive fp32": ("evo1_L1_hiddenA31_adamw32_s{s}_BEST", S(42, 44), S(0, 2)),
    "evo1 hidden canonicalized fp32": ("evo1_L1_hiddenCanon_adamw32_s{s}_BEST", S(42, 44), S(0, 2)),
}
CONTRASTS = [
    ("evo2 unlocked", "evo2 pretrained"),
    ("evo2 SpecDef naive (trainable C)", "evo2 pretrained"),
    ("evo2 SpecDef frozen C", "evo2 unlocked"),
    ("evo2 freeze-32", "evo2 unlocked"),
    ("evo2 hidden 2^17 naive", "evo2 pretrained"),
    ("evo2 hidden 2^32 naive", "evo2 pretrained"),
    ("evo2 hidden canonicalized", "evo2 unlocked"),
    ("evo1 unlocked", "evo1 pretrained"),
    ("evo1 SpecDef naive (trainable C)", "evo1 pretrained"),
    ("evo1 SpecDef frozen C", "evo1 unlocked"),
    # appended (AUDIT N.58)
    ("evo1 unlocked fp32", "evo1 pretrained"),
    ("evo1 SpecDef frozen C fp32", "evo1 unlocked fp32"),
    ("evo1 hidden canonicalized fp32", "evo1 unlocked fp32"),
    ("evo1 hidden 2^31 naive fp32", "evo1 pretrained"),
]


def rows_for(name, task):
    fmt, seeds, pseeds = ARMS[name]
    out = []
    for s in seeds:
        for j in pseeds:
            r = score(task, fmt.format(s=s) if s is not None else fmt, j)
            if r is None:
                continue
            out.append(dict(arm=name, cluster=f"{name}|{s}", trained=float(s is not None), probe=j,
                            auroc=0.5 if r == "diverged" else r[0]))
    return out


def fit(df, a, b):
    df = df.assign(isA=(df.arm == a).astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("auroc ~ isA", df, groups=np.ones(len(df)), re_formula="0",
                        vc_formula={"cluster": "0 + C(cluster):trained", "probe": "0 + C(probe)"}).fit(reml=True)
    lo, hi = m.conf_int().loc["isA"]
    vc = dict(zip(m.model.exog_vc.names, np.sqrt(np.maximum(m.vcomp, 0))))
    return m.params["isA"], lo, hi, vc.get("cluster", np.nan), vc.get("probe", np.nan), np.sqrt(m.scale)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", default="allclean", help="test mask; N.68 sensitivity: novel")
    M = ap.parse_args().mask
    sfx = "" if M == "allclean" else f"_{M}"
    if M != "allclean":   # swap the mask report_n28.score() applies; the predictions are unchanged
        import report_n28
        for t, s in report_n28.TASKS.items():
            report_n28.MASK[t] = np.load(f"{ROOT}/data/hvue_v2_splits/{s}/{t}_test_mask_{M}.npy")
    out = []
    for task in TASKS:
        for a, b in CONTRASTS:
            df = pd.DataFrame(rows_for(a, task) + rows_for(b, task))
            na, nb = df[df.arm == a], df[df.arm == b]
            if len(na) == 0 or len(nb) == 0:
                out.append(dict(task=task, contrast=f"{a} - {b}", note="not available yet")); continue
            est, lo, hi, sd_c, sd_p, sd_e = fit(df, a, b)
            out.append(dict(task=task, contrast=f"{a} - {b}", mean_A=na.auroc.mean(), mean_B=nb.auroc.mean(),
                            estimate=est, ci_lo=lo, ci_hi=hi,
                            clusters=f"{na.cluster.nunique()} vs {nb.cluster.nunique()}",
                            probe_seeds=f"{na.probe.nunique()} vs {nb.probe.nunique()}",
                            n_obs=f"{len(na)} vs {len(nb)}", sd_cluster=sd_c, sd_probe=sd_p, sd_resid=sd_e))
    df = pd.DataFrame(out)
    p = f"{ROOT}/results/probe_mixed{sfx}.csv"
    df.to_csv(p, index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.drop(columns=[c for c in ("note",) if c in df and df[c].isna().all()]).to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
