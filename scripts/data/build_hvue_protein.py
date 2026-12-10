"""Protein version of the Evo-2 HVUE v2 tasks for ESM3-open (AUDIT N.97).

Every row of the Evo-2 splits is kept in order (Host Tropism hard_70_1000bp; Pathogenicity and Transmissibility
hard_capped_1000bp), so labels, train/dev/test and the test masks align exactly with the nucleotide tasks.
Each fragment is translated in six frames with the standard code (a codon with any base other than ACGT -> X);
the input is the longest stop-free stretch (ties: frame order +1, +2, +3, -1, -2, -3, then earliest position).
Writes data/hvue_v2_protein/<config>/<task>_<split>.parquet (sequence, label, orf_len, frame, nt_len) and copies the
test masks; data/hvue_v2_protein/report.txt.
"""
import os, shutil
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASKS = {"Host_Tropism": "hard_70_1000bp", "Pathogenicity": "hard_capped_1000bp",
         "Transmissibility": "hard_capped_1000bp"}
B = "TCAG"
AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {a + b + c: AA[16 * i + 4 * j + k] for i, a in enumerate(B) for j, b in enumerate(B) for k, c in enumerate(B)}
COMP = str.maketrans("ACGTRYKMBVDHN", "TGCAYRMKVBHDN")


def translate(nt):
    return "".join(CODON.get(nt[i:i + 3], "X") for i in range(0, len(nt) - 2, 3))


def longest_orf(nt):
    nt = nt.upper().replace("U", "T")
    rc = nt.translate(COMP)[::-1]
    best = ("", "+1")
    for name, s, f in [("+1", nt, 0), ("+2", nt, 1), ("+3", nt, 2), ("-1", rc, 0), ("-2", rc, 1), ("-3", rc, 2)]:
        for seg in translate(s[f:]).split("*"):
            if len(seg) > len(best[0]):
                best = (seg, name)
    return best


def main():
    rep = []
    for task, cfg in TASKS.items():
        src = f"{ROOT}/data/hvue_v2_splits/{cfg}"; dst = f"{ROOT}/data/hvue_v2_protein/{cfg}"
        os.makedirs(dst, exist_ok=True)
        for sp in ("train", "dev", "test"):
            df = pd.read_parquet(f"{src}/{task}_{sp}.parquet")
            o = [longest_orf(s) for s in df["sequence"]]
            out = pd.DataFrame(dict(sequence=[p for p, _ in o], label=df["label"].values,
                                    orf_len=[len(p) for p, _ in o], frame=[f for _, f in o],
                                    nt_len=df["sequence"].str.len().values))
            out.to_parquet(f"{dst}/{task}_{sp}.parquet", index=False)
            L = out["orf_len"].values
            rep.append(f"{task:<17s} {sp:<5s} n={len(out):<5d} orf aa: min {L.min()} p10 {int(np.percentile(L, 10))} "
                       f"median {int(np.median(L))} max {L.max()}; <30 aa: {(L < 30).sum()}; X-containing: "
                       f"{out['sequence'].str.contains('X').sum()}; labels {out['label'].value_counts().to_dict()}")
        for f in os.listdir(src):
            if f.startswith(task + "_test_mask") and f.endswith(".npy"):
                shutil.copy2(f"{src}/{f}", f"{dst}/{f}")
    open(f"{ROOT}/data/hvue_v2_protein/report.txt", "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
