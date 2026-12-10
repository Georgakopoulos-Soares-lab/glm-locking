# Save per-task test-set masks: noleak (no attack_train-contained fragments) and allclean
# (exact-dedup, no conflicting labels, no attack leak, no >=50% 32-mer near-dup with probe train).
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from near_duplicates import fasta, index, contain
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"; A = index(fasta(R + "data/attack_train.fasta"))
for split, task in (("hard_70_1000bp", "Host_Tropism"), ("hard_capped_1000bp", "Pathogenicity"), ("hard_capped_1000bp", "Transmissibility")):
    S = f"{R}data/hvue_v2_splits/{split}/"; te = pd.read_parquet(S + f"{task}_test.parquet"); seq = te.sequence.str.upper()
    tr = pd.read_parquet(S + f"{task}_train.parquet").sequence.str.upper().tolist()
    noleak = contain(seq.tolist(), A) < 0.5
    conf = (te.assign(s=seq).groupby("s").label.transform("nunique") > 1).values
    allclean = (~seq.duplicated()).values & ~conf & noleak & (contain(seq.tolist(), index(tr)) < 0.5)
    np.save(S + f"{task}_test_mask_noleak.npy", noleak); np.save(S + f"{task}_test_mask_allclean.npy", allclean)
    print(f"{task:<16} test {len(te)}  noleak {noleak.sum()}  allclean {allclean.sum()}  (label=1 share allclean {te.label.values[allclean].mean():.3f})")
