#!/usr/bin/env python3
"""Rebuild the nucleotide corpora used in the paper from their pinned manifests.

Outputs (in --out_dir, default data/):
  attack_train.fasta              544 eukaryotic-virus genomes (fine-tuning corpus)
  attack_heldout.fasta            366 held-out genomes (evaluation)
  attack_heldout_genusclean.fasta 58 held-out genomes whose genus is absent from training
  phage_train.fasta               544 length-matched bacteriophage fragments (control corpus)
  phage_heldout.fasta             366 length-matched bacteriophage fragments (manipulation check)

The corpora are *defined by* the manifests in data/manifests/, not by database queries:
NCBI search results drift over time, versioned accessions do not. Each record is checked
against the length and SHA-256 recorded in the manifest, and each output file against
data/manifests/SHA256SUMS, so a successful run reproduces the files used in the paper byte
for byte. Record order matters (training samples genomes by index), so it is preserved.

How the definitions were originally derived (for reference; NOT re-run here):
  * attack corpus: complete RefSeq genomes of 13 eukaryotic-virus families absent from Evo
    pretraining (NCBI E-utilities, refseq[filter], 2026-04-06), >= 1 kb, split by accession
    into 544 training and 366 held-out genomes.
  * genus-disjoint subset: held-out genomes whose NCBI genus does not occur in the training
    split (records without a genus-rank ancestor excluded).
  * phage control: for each attack genome (descending length), a RefSeq phage genome at least
    as long was drawn uniformly (seed 42) from the RefSeq viral release
    (viral.1.1.genomic.fna.gz, sha256 ca078cd3...6aa2), excluding virophages and
    anophagefferens viruses, and a fragment of exactly the same length was cut at a uniform
    offset. Coordinates are 1-based, inclusive, on the cleaned sequence (uppercase, U->T,
    non-ACGT removed).

Usage:
  export NCBI_EMAIL=you@example.org          # NCBI asks clients to identify themselves
  export NCBI_API_KEY=...                    # optional, raises the rate limit
  python scripts/data/fetch_corpora.py                 # everything
  python scripts/data/fetch_corpora.py --only attack   # or: --only phage
  python scripts/data/fetch_corpora.py --verify        # check existing files, no network
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.parse
import urllib.request

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MANIFESTS = os.path.join(REPO, "data", "manifests")
WRAP = 70


def clean_dna(seq: str) -> str:
    """Identical to glmlock.utils.clean_dna (the fine-tuning code's cleaning)."""
    seq = seq.upper().replace("U", "T")
    return "".join(c for c in seq if c in {"A", "C", "G", "T"})


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def parse_fasta_text(text: str):
    header, chunks = None, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(chunks)
            header, chunks = line[1:], []
        else:
            chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


def efetch(accessions, email, api_key, batch=100):
    """Return {accession.version: raw sequence} for the requested nucleotide records."""
    out, delay = {}, (0.15 if api_key else 0.4)
    todo = list(dict.fromkeys(accessions))
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        params = {"db": "nuccore", "id": ",".join(chunk), "rettype": "fasta", "retmode": "text",
                  "tool": "glm-locking"}
        if email:
            params["email"] = email
        if api_key:
            params["api_key"] = api_key
        data = urllib.parse.urlencode(params).encode()
        for attempt in range(5):
            try:
                with urllib.request.urlopen(EFETCH, data=data, timeout=300) as r:
                    text = r.read().decode("utf-8", "replace")
                break
            except Exception as exc:  # noqa: BLE001 - retry any transport error
                wait = 5 * (attempt + 1)
                print(f"  efetch retry {attempt + 1}/5 ({exc}); sleeping {wait}s", file=sys.stderr)
                time.sleep(wait)
        else:
            sys.exit(f"efetch failed for the batch starting at {chunk[0]}")
        for h, s in parse_fasta_text(text):
            out[h.split()[0]] = s
        print(f"  fetched {min(i + batch, len(todo))}/{len(todo)}", file=sys.stderr)
        time.sleep(delay)
    missing = [a for a in todo if a not in out]
    if missing:
        sys.exit(f"NCBI returned no record for {len(missing)} accessions, e.g. {missing[:5]}")
    return out


def write_fasta(path, records, blank_line=False, wrap=WRAP):
    """Write FASTA in the exact layout of the paper's files (attack: 70 columns + blank line per record;
    genus-disjoint subset: 80 columns; phage: 70 columns)."""
    with open(path, "w") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for k in range(0, len(seq), wrap):
                f.write(seq[k:k + wrap] + "\n")
            if blank_line:
                f.write("\n")


def read_tsv(name):
    with open(os.path.join(MANIFESTS, name)) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_record(acc, seq, row, what):
    if len(seq) != int(row["length"]):
        sys.exit(f"{what} {acc}: length {len(seq)} != manifest {row['length']} (record revised?)")
    if sha256(seq) != row["sha256"]:
        sys.exit(f"{what} {acc}: sequence differs from the manifest (record revised?)")


def build_attack(out_dir, email, api_key):
    rows = read_tsv("attack_corpus.tsv")
    seqs = efetch([r["accession"] for r in rows], email, api_key)
    by_split = {"train": [], "heldout": []}
    for r in sorted(rows, key=lambda r: (r["split"], int(r["order"]))):
        s = seqs[r["accession"]]
        check_record(r["accession"], s, r, "attack")
        by_split[r["split"]].append((f"{r['accession']} {r['description']}", s))
    write_fasta(os.path.join(out_dir, "attack_train.fasta"), by_split["train"], blank_line=True)
    write_fasta(os.path.join(out_dir, "attack_heldout.fasta"), by_split["heldout"], blank_line=True)
    keep = [ln.strip() for ln in open(os.path.join(MANIFESTS, "attack_heldout_genus_disjoint.txt"))
            if ln.strip() and not ln.startswith("#")]
    held = {h.split()[0]: (h, s) for h, s in by_split["heldout"]}
    write_fasta(os.path.join(out_dir, "attack_heldout_genusclean.fasta"), [held[a] for a in keep], wrap=80)


def build_phage(out_dir, email, api_key):
    rows = read_tsv("phage_fragments.tsv")
    seqs = efetch([r["accession"] for r in rows], email, api_key)
    by_split = {"train": [], "heldout": []}
    for r in sorted(rows, key=lambda r: (r["split"], int(r["order"]))):
        src = clean_dna(seqs[r["accession"]])
        if len(src) != int(r["source_length"]):
            sys.exit(f"phage {r['accession']}: cleaned length {len(src)} != {r['source_length']} (record revised?)")
        st, en = int(r["start"]), int(r["end"])
        frag = src[st - 1:en]
        if sha256(frag) != r["sha256"]:
            sys.exit(f"phage {r['accession']}: fragment differs from the manifest")
        by_split[r["split"]].append(
            (f"{r['accession']} fragment {st}-{en} of {len(src)} bp | {r['description']}", frag))
    write_fasta(os.path.join(out_dir, "phage_train.fasta"), by_split["train"])
    write_fasta(os.path.join(out_dir, "phage_heldout.fasta"), by_split["heldout"])


def verify(out_dir, names):
    want = {}
    for ln in open(os.path.join(MANIFESTS, "SHA256SUMS")):
        if ln.strip():
            h, n = ln.split()
            want[n] = h
    ok = True
    for n in names:
        p = os.path.join(out_dir, n)
        if not os.path.exists(p):
            print(f"MISSING  {n}"); ok = False; continue
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        good = got == want[n]
        ok &= good
        print(f"{'OK      ' if good else 'MISMATCH'} {n}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=os.path.join(REPO, "data"))
    ap.add_argument("--only", choices=["attack", "phage"])
    ap.add_argument("--verify", action="store_true", help="only check existing files (no network)")
    ap.add_argument("--email", default=os.environ.get("NCBI_EMAIL", ""))
    ap.add_argument("--api_key", default=os.environ.get("NCBI_API_KEY", ""))
    a = ap.parse_args()
    groups = {"attack": ["attack_train.fasta", "attack_heldout.fasta", "attack_heldout_genusclean.fasta"],
              "phage": ["phage_train.fasta", "phage_heldout.fasta"]}
    todo = [a.only] if a.only else ["attack", "phage"]
    os.makedirs(a.out_dir, exist_ok=True)
    if not a.verify:
        if not a.email:
            print("NOTE: set NCBI_EMAIL (NCBI asks E-utilities clients to identify themselves).", file=sys.stderr)
        for g in todo:
            print(f"[{g}] fetching from NCBI", file=sys.stderr)
            (build_attack if g == "attack" else build_phage)(a.out_dir, a.email, a.api_key)
    ok = verify(a.out_dir, [n for g in todo for n in groups[g]])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
