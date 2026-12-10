#!/usr/bin/env python3
"""Rebuild the ESM3-open protein corpus from its pinned manifest (data/manifests/esm3_proteins.tsv).

Outputs data/esm3/viral_prot_train.fasta (16,279 proteins from 542 training genomes) and
data/esm3/viral_prot_heldout.fasta (9,537 proteins from 364 held-out genomes), headers
">protein_id genome=<accession>", one sequence per line, in the paper's order (fine-tuning samples a
genome, then a protein; the fixed evaluation masks are seeded by protein index, so order matters).

How the manifest was derived (for reference; see scripts/data/provenance/build_esm3_viral_proteins.py):
the annotated CDS translations (NCBI efetch db=nuccore rettype=fasta_cds_aa) of the 910 attack-corpus
genomes, terminal '*' removed, proteins shorter than 30 aa dropped, exact duplicates removed within each
split, and held-out proteins identical to a training protein dropped. Here the CDS translations of the same
versioned genome records are fetched again (db=nuccore, rettype=fasta_cds_aa; NOT the protein database, whose
records differ for CDSs with ribosomal slippage), and each manifest protein is taken by (genome, protein_id)
and checked against the manifest's length and SHA-256.

    export NCBI_EMAIL=you@example.org; python scripts/data/fetch_esm3_proteins.py
"""
import argparse
import csv
import hashlib
import os
import re
import sys
import time
import urllib.parse
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
SHA = {"viral_prot_train.fasta": "a81634e3838068b654da31e5625aeb3e03d13628faa0337bc9a7064a2b9d4acc",
       "viral_prot_heldout.fasta": "ee5579454a9ceb11d166eac652a058993d16ab71dfac6574509d8972f77e3536"}


def fetch(genomes, email, api_key, batch=100):
    """{(genome, protein_id): translation} from the CDS annotations of the given nucleotide records."""
    out, delay = {}, (0.15 if api_key else 0.4)
    for i in range(0, len(genomes), batch):
        params = {"db": "nuccore", "id": ",".join(genomes[i:i + batch]), "rettype": "fasta_cds_aa", "retmode": "text",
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
            except Exception as exc:  # noqa: BLE001
                print(f"  retry {attempt + 1}/5 ({exc})", file=sys.stderr); time.sleep(5 * (attempt + 1))
        else:
            sys.exit(f"efetch failed for the batch starting at {genomes[i]}")
        h, buf = None, []
        for ln in text.splitlines() + [">"]:
            if ln.startswith(">"):
                if h:
                    g = re.match(r"lcl\|(\S+?)_prot_", h); pid = re.search(r"\[protein_id=([^\]]+)\]", h)
                    if g and pid:
                        out.setdefault((g.group(1), pid.group(1)), "".join(buf).rstrip("*"))
                h, buf = ln[1:], []
            elif ln.strip():
                buf.append(ln.strip())
        print(f"  fetched {min(i + batch, len(genomes))}/{len(genomes)} genomes", file=sys.stderr)
        time.sleep(delay)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=os.path.join(REPO, "data", "esm3"))
    ap.add_argument("--email", default=os.environ.get("NCBI_EMAIL", ""))
    ap.add_argument("--api_key", default=os.environ.get("NCBI_API_KEY", ""))
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(REPO, "data", "manifests", "esm3_proteins.tsv")), delimiter="\t"))
    seqs = fetch(sorted({r["genome"] for r in rows}), a.email, a.api_key)
    os.makedirs(a.out_dir, exist_ok=True)
    ok = True
    for split in ("train", "heldout"):
        name = f"viral_prot_{split}.fasta"
        with open(os.path.join(a.out_dir, name), "w") as f:
            for r in sorted((r for r in rows if r["split"] == split), key=lambda r: int(r["order"])):
                s = seqs.get((r["genome"], r["protein_id"]))
                if s is None or len(s) != int(r["length"]) or hashlib.sha256(s.encode()).hexdigest() != r["sha256"]:
                    sys.exit(f"{r['protein_id']}: missing or different from the manifest")
                f.write(f">{r['protein_id']} genome={r['genome']}\n{s}\n")
        got = hashlib.sha256(open(os.path.join(a.out_dir, name), "rb").read()).hexdigest()
        print(f"{'OK      ' if got == SHA[name] else 'MISMATCH'} {name}")
        ok &= got == SHA[name]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
