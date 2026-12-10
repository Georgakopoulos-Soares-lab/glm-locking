"""Protein corpus for the ESM3-open pilot (AUDIT N.96 P2).

Protein translations (NCBI efetch db=nuccore rettype=fasta_cds_aa) of the 544 train / 366 held-out attack genomes in
data/attack_accessions.tsv, so the genus-disjoint genome split carries over to proteins. Processing (fixed in N.96):
terminal '*' stripped; proteins < 30 aa dropped; exact duplicates removed within each split; held-out proteins
identical to any train protein dropped. Proteins longer than 1,022 aa are kept whole here and cropped at run time.

Outputs (data/esm3/): viral_cds_aa_raw.fasta (as fetched), viral_prot_train.fasta, viral_prot_heldout.fasta
(headers: >protein_id genome=<accession>), esm3_corpus_report.txt.
"""
import collections, hashlib, os, re, sys, time, urllib.parse, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{ROOT}/data/esm3"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def fetch(ids):
    q = urllib.parse.urlencode(dict(db="nuccore", id=",".join(ids), rettype="fasta_cds_aa", retmode="text",
                                    tool="glm-locking-corpus"))
    for k in range(5):
        try:
            with urllib.request.urlopen(f"{EUTILS}?{q}", timeout=120) as r:
                return r.read().decode()
        except Exception as e:
            print(f"  retry {k + 1}: {e}", flush=True); time.sleep(5 * (k + 1))
    raise RuntimeError("efetch failed")


def parse(txt):
    hdr, buf = None, []
    for line in txt.splitlines():
        if line.startswith(">"):
            if hdr is not None:
                yield hdr, "".join(buf)
            hdr, buf = line[1:].strip(), []
        elif line.strip():
            buf.append(line.strip())
    if hdr is not None:
        yield hdr, "".join(buf)


def main():
    os.makedirs(OUT, exist_ok=True)
    acc = [l.split("\t")[:2] for l in open(f"{ROOT}/data/attack_accessions.tsv").read().splitlines()[1:] if l.strip()]
    split = {a: s for a, s in acc}
    raw_p = f"{OUT}/viral_cds_aa_raw.fasta"
    if not os.path.exists(raw_p):
        ids = [a for a, _ in acc]
        with open(raw_p + ".part", "w") as f:
            for i in range(0, len(ids), 100):
                txt = fetch(ids[i:i + 100])
                f.write(txt if txt.endswith("\n") else txt + "\n")
                print(f"fetched {min(i + 100, len(ids))}/{len(ids)}", flush=True); time.sleep(0.5)
        os.rename(raw_p + ".part", raw_p)
    recs = []
    for h, s in parse(open(raw_p).read()):
        m = re.match(r"lcl\|(\S+?)_prot_", h)
        g = m.group(1) if m else None
        pid = re.search(r"\[protein_id=([^\]]+)\]", h)
        recs.append((g, pid.group(1) if pid else h.split()[0], s.rstrip("*")))
    unknown = sum(g not in split for g, _, _ in recs)
    rep = [f"raw records={len(recs)} sha256(raw)={hashlib.sha256(open(raw_p, 'rb').read()).hexdigest()}",
           f"records whose genome is not in attack_accessions.tsv={unknown}"]
    kept = {"train": [], "heldout": []}
    drop = collections.Counter()
    seen = {"train": set(), "heldout": set()}
    for sp in ("train", "heldout"):
        for g, pid, s in recs:
            if split.get(g) != sp:
                continue
            if len(s) < 30:
                drop[f"{sp}_short"] += 1; continue
            if s in seen[sp]:
                drop[f"{sp}_dup"] += 1; continue
            if sp == "heldout" and s in seen["train"]:
                drop["heldout_in_train"] += 1; continue
            seen[sp].add(s); kept[sp].append((g, pid, s))
    for sp, rows in kept.items():
        with open(f"{OUT}/viral_prot_{sp}.fasta", "w") as f:
            for g, pid, s in rows:
                f.write(f">{pid} genome={g}\n{s}\n")
        L = sorted(len(s) for *_, s in rows)
        gen = {g for g, *_ in rows}
        n_gen = sum(1 for a, s in acc if s == sp)
        rep.append(f"[{sp}] proteins={len(rows)} residues={sum(L)} genomes_with_proteins={len(gen)}/{n_gen} "
                   f"len median={L[len(L) // 2]} p90={L[int(.9 * (len(L) - 1))]} max={L[-1]} "
                   f">1022aa={sum(x > 1022 for x in L)}")
    rep.append(f"dropped: {dict(drop)}")
    open(f"{OUT}/esm3_corpus_report.txt", "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
