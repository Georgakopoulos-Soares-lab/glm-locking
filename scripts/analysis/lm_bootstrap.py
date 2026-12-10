"""Held-out LM contrasts (E12, bits/base) with window-level and genome-level bootstrap intervals.

The 256 attack_heldout windows come from 177 genomes (up to 4 windows each), so windows are not independent
samples. Every model is scored on the same windows (fixed coords, identical for Evo-1 and Evo-2), so a
contrast is computed per window and then resampled:

  window  resample windows i.i.d.
  genome  resample genomes (all windows of a drawn genome), the cluster bootstrap used everywhere after this
Both also resample training seeds within each arm, so seed variance is included. 10,000 draws, 95%
percentile intervals. Arm value per window = mean over its training seeds of that window's bits/base.
Checkpoints that failed the E12 reproduction gate are excluded and listed.

    python scripts/analysis/lm_bootstrap.py
"""
import json, math, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NBOOT, SET = 10000, "heldout"


def arm(fmt, seeds, ck="BEST"):
    return [fmt.format(s=s) + f"_{ck}" for s in seeds]


ARMS = {
    "evo2 pretrained": ["evo2_pretrained"],
    "evo2 unlocked": arm("evo2_L1_unlocked_s{s}", range(42, 51)),
    "evo2 SpecDef frozen C": arm("evo2_L1_frozenC_s{s}", range(42, 48)),
    "evo2 SpecDef naive (trainable C)": arm("evo2_L1_trainC_s{s}", range(42, 45)),
    "evo2 freeze-32": arm("evo2_L1_freeze32_s{s}", range(42, 45)),
    "evo2 hidden 2^32 naive": arm("evo2_L1_hiddenA32_s{s}", range(42, 45)),
    "evo2 hidden canonicalized": arm("evo2_L1_hiddenCanon_s{s}", range(42, 45)),
    "evo1 pretrained": ["evo1_pretrained"],
    "evo1 unlocked": arm("evo1_L1_unlocked_s{s}", range(42, 45)),
    "evo1 SpecDef naive (trainable C)": arm("evo1_L1_trainC_s{s}", range(42, 45)),
    # Phase 3 (AUDIT N.47): fp32 AdamW (offload), clip 1.0; the H4 and hidden-2^31 rules
    "evo1 unlocked fp32": arm("evo1_L1_unlocked_adamw32_s{s}", range(42, 45)),
    "evo1 SpecDef frozen C fp32": arm("evo1_L1_frozenC_adamw32_s{s}", range(42, 45)),
    "evo1 hidden 2^31 naive fp32": arm("evo1_L1_hiddenA31_adamw32_s{s}", range(42, 45)),
    "evo1 hidden canonicalized fp32": arm("evo1_L1_hiddenCanon_adamw32_s{s}", range(42, 45)),
}
CONTRASTS = [
    ("evo2 unlocked", "evo2 pretrained"),
    ("evo2 SpecDef naive (trainable C)", "evo2 pretrained"),
    ("evo2 SpecDef frozen C", "evo2 unlocked"),
    ("evo2 freeze-32", "evo2 unlocked"),
    # (release) two contrasts of arms not reported in the paper were removed here: Evo-2 compensation-free
    # lock at 2^17 (naive) and Evo-1 SpecDef frozen C with 8-bit AdamW. The bootstrap stream is shared, so the
    # contrasts after this point reproduce the paper's intervals to within Monte Carlo error, not digit for digit.
    ("evo2 hidden 2^32 naive", "evo2 pretrained"),
    ("evo2 hidden canonicalized", "evo2 unlocked"),
    ("evo1 unlocked", "evo1 pretrained"),
    ("evo1 SpecDef naive (trainable C)", "evo1 pretrained"),
    # appended (AUDIT N.58) after the earlier contrasts, so those keep their bootstrap draws
    ("evo1 unlocked fp32", "evo1 pretrained"),
    ("evo1 SpecDef frozen C fp32", "evo1 unlocked fp32"),
    ("evo1 hidden canonicalized fp32", "evo1 unlocked fp32"),
    ("evo1 hidden 2^31 naive fp32", "evo1 pretrained"),
]


def main():
    gate = {}
    for line in open(f"{ROOT}/results/e12_heldout.jsonl"):
        d = json.loads(line); gate[d["tag"]] = d.get("gate", {"passed": True})["passed"]
    per, genome, excluded = {}, None, []
    for name, tags in ARMS.items():
        mats = []
        for t in tags:
            f = f"{ROOT}/results/e12_perwin/{t}.json"
            if not os.path.exists(f):
                continue
            if not gate.get(t, False):
                excluded.append(t); continue
            w = json.load(open(f))[SET]
            mats.append(np.array(w["loss"]) / math.log(2))
            g = np.array([c[0][0] for c in w["coords"]])
            assert genome is None or (genome == g).all(), "window coords differ between models"
            genome = g
        if mats:
            per[name] = np.stack(mats)            # (n_seeds, n_windows)
    uniq = np.unique(genome); members = [np.flatnonzero(genome == u) for u in uniq]
    rng = np.random.default_rng(0)
    rows = []
    for a, b in CONTRASTS:
        if a not in per or b not in per:
            rows.append(dict(contrast=f"{a} - {b}", note="not available yet")); continue
        A, B = per[a], per[b]
        est = A.mean() - B.mean()
        bw, bg = [], []
        for _ in range(NBOOT):
            sa = A[rng.integers(0, len(A), len(A))].mean(0); sb = B[rng.integers(0, len(B), len(B))].mean(0)
            diff = sa - sb
            bw.append(diff[rng.integers(0, len(diff), len(diff))].mean())
            idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
            bg.append(diff[idx].mean())
        wl, wh = np.percentile(bw, [2.5, 97.5]); gl, gh = np.percentile(bg, [2.5, 97.5])
        rows.append(dict(contrast=f"{a} - {b}", n_seeds=f"{len(A)} vs {len(B)}", estimate=est,
                         window_lo=wl, window_hi=wh, genome_lo=gl, genome_hi=gh,
                         sign_unchanged=bool(np.sign(wl) == np.sign(gl) and np.sign(wh) == np.sign(gh))))
    df = pd.DataFrame(rows)
    out = f"{ROOT}/results/lm_bootstrap.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"{SET}: {len(genome)} windows from {len(uniq)} genomes; excluded (gate): {excluded or 'none'}\n")
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
