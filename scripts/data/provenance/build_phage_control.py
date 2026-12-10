"""Build the length-matched bacteriophage control corpus (AUDIT N.96).

Why length-matched: finetune.py samples a genome uniformly (build_batch: random.choice over sequences),
then a 1,024-bp window inside it. Genome count and the length distribution therefore set what the model
sees, not only the total bases. Each attack genome gets one phage genome of similar length.

Source: RefSeq viral genomic release on disk (viral.1.1.genomic.fna.gz, sha256 recorded in the report).
Eligible: header contains "phage" (case-insensitive; this keeps crAssphage, cyanophage, coliphage,
prophage, ...) and does not contain "virophage" (virophages infect eukaryotic giant viruses) or
"anophagefferens" (Aureococcus anophagefferens virus, a eukaryotic algal virus); cleaned length >= 1,024
(clean_dna, the fine-tune's own cleaning); accession not in data/attack_accessions.tsv.

Matching (seed 42), fragment version (AUDIT N.96; the +-5% whole-genome version matched only 256/544 genomes,
because eukaryotic attack genomes are much shorter than RefSeq phages, median 13 kb vs 46 kb, KS 0.28):
attack genomes in descending cleaned length; for each, draw uniformly among unused phage genomes at least as
long, then cut one contiguous fragment of exactly that length at a uniform random offset. Genome count, the
length distribution and total bases then equal the attack corpus exactly, and every fragment comes from a
different phage genome.
Train: matched to the 544 attack_train genomes. Held-out (manipulation check only): matched to the 366
attack_heldout genomes from phage genomes not used for train, so the two phage sets share no genome.
"""
import gzip, hashlib, math, os, random, re, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from src.utils import clean_dna, load_sequences

SRC = os.environ.get("REFSEQ_VIRAL", f"{ROOT}/data/refseq_viral/viral.1.1.genomic.fna.gz")
PAT = re.compile(r"phage", re.I)
NOT_PROK = re.compile(r"virophage|anophagefferens", re.I)
TOL = math.log(1.05)


def read_fasta_gz(p):
    hdr, buf = None, []
    with gzip.open(p, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if hdr is not None:
                    yield hdr, clean_dna("".join(buf))
                hdr, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
    if hdr is not None:
        yield hdr, clean_dna("".join(buf))


def match(targets, pool, used, rng):
    picks = []
    for t in sorted(targets, reverse=True):
        cand = [i for i, (_, s) in enumerate(pool) if i not in used and len(s) >= t]
        if not cand:
            raise RuntimeError(f"no unused phage genome >= {t} bp")
        i = rng.choice(cand); off = rng.randint(0, len(pool[i][1]) - t)
        used.add(i); picks.append((t, i, off))
    return picks


def host(h):
    m = re.search(r"(\S+)\s+\w*phage", h, re.I)
    return m.group(1) if m else "other"


def ks(a, b):
    a, b = sorted(a), sorted(b); xs = sorted(set(a) | set(b)); import bisect
    return max(abs(bisect.bisect_right(a, x) / len(a) - bisect.bisect_right(b, x) / len(b)) for x in xs)


def q(v):
    v = sorted(v); return [v[int(p * (len(v) - 1))] for p in (0, .1, .25, .5, .75, .9, 1)]


def main():
    sha = hashlib.sha256(open(SRC, "rb").read()).hexdigest()
    attack_acc = set()
    for line in open(f"{ROOT}/data/attack_accessions.tsv"):
        for tok in line.split():
            if re.match(r"^[A-Z]{1,2}_?\d+(\.\d+)?$", tok):
                attack_acc.add(tok.split(".")[0])
    pool, n_hdr, n_short, n_overlap = [], 0, 0, 0
    for h, s in read_fasta_gz(SRC):
        if not PAT.search(h) or NOT_PROK.search(h):
            continue
        n_hdr += 1
        if len(s) < 1024:
            n_short += 1; continue
        if h.split()[0].split(".")[0] in attack_acc:
            n_overlap += 1; continue
        pool.append((h, s))
    pool.sort(key=lambda x: x[0])           # deterministic order before seeded draws
    tr = [len(s) for s in load_sequences(f"{ROOT}/data/attack_train.fasta", 1024)]
    ho = [len(s) for s in load_sequences(f"{ROOT}/data/attack_heldout.fasta", 1024)]
    rng = random.Random(42); used = set()
    p_tr = match(tr, pool, used, rng)
    p_ho = match(ho, pool, used, rng)
    rep = [f"source={SRC}", f"sha256={sha}", f"pattern={PAT.pattern} minus {NOT_PROK.pattern} (case-insensitive)",
           f"eligible_headers={n_hdr} too_short={n_short} attack_overlap={n_overlap} pool={len(pool)}",
           f"attack_accessions_parsed={len(attack_acc)}", "seed=42 matching=exact-length fragment, one per distinct phage genome"]
    for name, picks, tgt in (("phage_train", p_tr, tr), ("phage_heldout", p_ho, ho)):
        out = f"{ROOT}/data/{name}.fasta"
        with open(out, "w") as f:
            for t, i, off in picks:
                h, s = pool[i]
                frag = s[off:off + t]
                f.write(f">{h.split()[0]} fragment {off + 1}-{off + t} of {len(s)} bp | {' '.join(h.split()[1:])}\n")
                for k in range(0, len(frag), 70):
                    f.write(frag[k:k + 70] + "\n")
        L = [t for t, _, _ in picks]
        src_len = [len(pool[i][1]) for _, i, _ in picks]
        hosts = Counter(host(pool[i][0]) for _, i, _ in picks)
        rep += ["", f"[{name}] n={len(L)} bases={sum(L)} distinct_source_genomes={len({i for _, i, _ in picks})} "
                f"attack_target_n={len(tgt)} attack_target_bases={sum(tgt)}",
                f"  length quantiles (0,.1,.25,.5,.75,.9,1) fragments={q(L)}", f"  attack={q(tgt)}",
                f"  KS(fragment, attack lengths)={ks(L, tgt):.4f}",
                f"  source genome length quantiles={q(src_len)}; fragment/source fraction median="
                f"{sorted(t / len(pool[i][1]) for t, i, _ in picks)[len(picks) // 2]:.3f}",
                f"  whole-genome fragments (fragment == source)={sum(t == len(pool[i][1]) for t, i, _ in picks)}",
                f"  top host words (token before 'phage'): {hosts.most_common(12)}",
                f"  distinct host words: {len(hosts)}"]
    open(f"{ROOT}/data/phage_control_report.txt", "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
