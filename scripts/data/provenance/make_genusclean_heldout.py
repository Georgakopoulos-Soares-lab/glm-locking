#!/usr/bin/env python3
"""Carve a genus-disjoint evaluation set out of the existing held-out split.

The published split is accession-disjoint but NOT taxonomically disjoint: 81.4% of
held-out sequences share an NCBI genus with the training set and 100% share a
family (see paper/CORRECTIONS.md C2). Retraining on a rebuilt split would confound
"corrected numerics" with "different training data", so instead we keep the
original 544-genome training set and restrict the EVALUATION set to held-out
genomes whose genus does not occur in training. Records with no genus-rank
ancestor are dropped, since disjointness cannot be verified for them.

  python scripts/fetch_taxonomy.py          # -> data/attack_taxonomy.json
  python scripts/make_genusclean_heldout.py # -> data/attack_heldout_genusclean.fasta
"""
import json, argparse

def read_fasta(path):
    name, buf = None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if name: yield name, "".join(buf)
                name, buf = line.rstrip("\n"), []
            else:
                buf.append(line.strip())
    if name: yield name, "".join(buf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taxonomy", default="data/attack_taxonomy.json")
    ap.add_argument("--heldout", default="data/attack_heldout.fasta")
    ap.add_argument("--out", default="data/attack_heldout_genusclean.fasta")
    ap.add_argument("--report", default="data/attack_heldout_genusclean_report.txt")
    a = ap.parse_args()

    recs = json.load(open(a.taxonomy))
    train_genera = {r["genus"] for r in recs if r["split"] == "train" and r["genus"]}
    keep, why = set(), {"no_genus": 0, "genus_in_train": 0, "kept": 0}
    for r in recs:
        if r["split"] != "heldout":
            continue
        if not r["genus"]:
            why["no_genus"] += 1
        elif r["genus"] in train_genera:
            why["genus_in_train"] += 1
        else:
            keep.add(r["accession"]); why["kept"] += 1

    n = 0
    with open(a.out, "w") as f:
        for hdr, seq in read_fasta(a.heldout):
            acc = hdr[1:].split()[0]
            if acc in keep:
                f.write(hdr + "\n")
                for i in range(0, len(seq), 80):
                    f.write(seq[i:i + 80] + "\n")
                n += 1

    lines = [f"train_genera={len(train_genera)}",
             f"heldout dropped (no genus-rank ancestor): {why['no_genus']}",
             f"heldout dropped (genus also in train):    {why['genus_in_train']}",
             f"heldout kept (genus-disjoint):            {why['kept']}",
             f"sequences written to {a.out}: {n}"]
    open(a.report, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
