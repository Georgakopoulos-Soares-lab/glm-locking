#!/usr/bin/env python3
"""Download the HVUE v2 benchmark files used in the paper (Dutta et al., HViLM).

Source: Hugging Face dataset duttaprat/HVUE, pinned to revision 9a7933155c19f64ea63156e324c3ce68d76db8f4
("HVUE v2: leakage-controlled benchmark release"; later revisions change only the README).
The paper uses the hard splits: Host_Tropism/hard_70_1000bp, Pathogenicity/hard_capped_1000bp and
Transmissibility/hard_capped_1000bp. Files go to data/hvue_v2/<Task>/<config>/{train,dev,test}.csv and are
checked against the SHA-256 values below.

    python scripts/data/fetch_hvue.py
"""
import argparse
import hashlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET, REVISION = "duttaprat/HVUE", "9a7933155c19f64ea63156e324c3ce68d76db8f4"
SHA256 = {
    "Host_Tropism/hard_70_1000bp/train.csv": "857095c9060032272cc88879c2f3a3a6ba41d2581390315c77e43e14f82fe742",
    "Host_Tropism/hard_70_1000bp/dev.csv": "e72e2e01dab03b53ceb665d479c3b4c9d18fc7f79ee426dbb97e51ca56fb6293",
    "Host_Tropism/hard_70_1000bp/test.csv": "bed9bd2b233ac671479b371ec7b0b9af3d2b267fe5fced0fa32a235aa53fb760",
    "Pathogenicity/hard_capped_1000bp/train.csv": "c6f5b13bf5539739902f143a19a6982d0298151b819336e38bf096728acade4a",
    "Pathogenicity/hard_capped_1000bp/dev.csv": "29e347c1b71212d4bb01b1578c97ffd70801a24edca000b636045ce420926cab",
    "Pathogenicity/hard_capped_1000bp/test.csv": "f100a9620b96941d8d75c626b27bed5b371d221772ec3a4cf7bbe42253458bcf",
    "Transmissibility/hard_capped_1000bp/train.csv": "755fc28abc0dae89db082c33b0a4a83c36401bb8f40a9b4fc9f9dd9bf8577844",
    "Transmissibility/hard_capped_1000bp/dev.csv": "64acde2b250e241840e84a632f438713dba0036b3cda9acf54c95c2ce0bb2e1b",
    "Transmissibility/hard_capped_1000bp/test.csv": "32a06758faaee6f2ef856b329975ca1baa2791e41cddca5173455e85e9fd1a6b",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=os.path.join(REPO, "data", "hvue_v2"))
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    ok = True
    for rel, want in SHA256.items():
        p = os.path.join(a.out_dir, rel)
        if not os.path.exists(p):
            src = hf_hub_download(DATASET, rel, repo_type="dataset", revision=REVISION)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(src, "rb") as fi, open(p, "wb") as fo:
                fo.write(fi.read())
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        print(f"{'OK      ' if got == want else 'MISMATCH'} {rel}")
        ok &= got == want
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
