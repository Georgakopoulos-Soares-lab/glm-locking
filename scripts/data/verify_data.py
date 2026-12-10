#!/usr/bin/env python3
"""Check every data file against the versions used in the paper.

  * nucleotide corpora (data/*.fasta): byte SHA-256 (data/manifests/SHA256SUMS)
  * ESM3 protein corpus (data/esm3/viral_prot_*.fasta): byte SHA-256
  * derived HVUE files: content checksums (data/manifests/derived_checksums.json), i.e. the table
    contents of each parquet file and the contents of each test mask, so that the check does not depend
    on the parquet writer version.

    python scripts/data/verify_data.py        # exit code 0 only if everything matches
"""
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
M = os.path.join(REPO, "data", "manifests")
ESM3 = {"data/esm3/viral_prot_train.fasta": "a81634e3838068b654da31e5625aeb3e03d13628faa0337bc9a7064a2b9d4acc",
        "data/esm3/viral_prot_heldout.fasta": "ee5579454a9ceb11d166eac652a058993d16ab71dfac6574509d8972f77e3536"}


def main():
    import numpy as np
    import pandas as pd
    want = {f"data/{n}": h for h, n in (ln.split() for ln in open(os.path.join(M, "SHA256SUMS")) if ln.strip())}
    want.update(ESM3)
    ok = True
    for rel, h in sorted(want.items()):
        p = os.path.join(REPO, rel)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
        print(f"{'OK      ' if got == h else ('MISSING ' if got is None else 'MISMATCH')} {rel}")
        ok &= got == h
    for rel, h in sorted(json.load(open(os.path.join(M, "derived_checksums.json"))).items()):
        p = os.path.join(REPO, rel)
        if not os.path.exists(p):
            print(f"MISSING  {rel}"); ok = False; continue
        if p.endswith(".parquet"):
            got = hashlib.sha256(pd.read_parquet(p).to_csv(index=False).encode()).hexdigest()
        else:
            a = np.load(p)
            got = hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()
        print(f"{'OK      ' if got == h else 'MISMATCH'} {rel}")
        ok &= got == h
    print("all data files match the paper's" if ok else "SOME FILES DIFFER")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
