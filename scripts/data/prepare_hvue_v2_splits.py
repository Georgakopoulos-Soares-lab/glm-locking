#!/usr/bin/env python
"""Build hvue_lora_v2-compatible splits from HVUE v2 configs.

v1 (data/hvue_splits) is homology-contaminated: ~40% of test sequences in
Pathogenecity/Transmissibility have a >=0.99-cosine 4-mer twin in train and a
1-NN lookup scores 0.90-0.93, so the task is retrieval rather than knowledge.
v2 ships identity-clustered `hard_*` configs. This converts them to the
`<splits>/<Task>_{train,dev,test}.parquet` layout the LoRA script expects.

Subsamples to 6000/2000/4000 class-balanced (same as v1) so v1-vs-v2 numbers are
directly comparable; sequence length is 1000bp in both.
"""
import argparse, os
import numpy as np, pandas as pd

CONFIGS = {
    "Transmissibility": ["hard_capped_1000bp", "standard_capped_1000bp"],
    "Pathogenicity":    ["hard_capped_1000bp", "standard_capped_1000bp"],
    "Host_Tropism":     ["hard_70_1000bp",     "standard_95_1000bp"],
}
N = {"train": 6000, "dev": 2000, "test": 4000}

def balanced(df, n, seed):
    rng = np.random.RandomState(seed)
    parts, per = [], n // df["label"].nunique()
    for lab, g in df.groupby("label"):
        take = min(per, len(g))
        parts.append(g.iloc[rng.choice(len(g), take, replace=False)])
    out = pd.concat(parts)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/hvue_v2")
    ap.add_argument("--out",  default="data/hvue_v2_splits")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for task, cfgs in CONFIGS.items():
        for cfg in cfgs:
            src = os.path.join(a.root, task, cfg)
            if not os.path.isdir(src):
                print(f"  SKIP {task}/{cfg} (missing)"); continue
            dst = os.path.join(a.out, cfg); os.makedirs(dst, exist_ok=True)
            for split in ("train", "dev", "test"):
                f = os.path.join(src, f"{split}.csv")
                df = pd.read_csv(f)
                df = df[["sequence", "label"]].dropna()
                df = df[df["sequence"].astype(str).str.len() > 50]
                sub = balanced(df, N[split], a.seed)
                p = os.path.join(dst, f"{task}_{split}.parquet")
                sub.to_parquet(p, index=False)
                print(f"  {task}/{cfg}/{split}: {len(df)} -> {len(sub)} "
                      f"(label_mean={sub['label'].mean():.3f})", flush=True)
if __name__ == "__main__":
    main()
