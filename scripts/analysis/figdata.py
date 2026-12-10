"""Data access for the figure scripts. Every function reads a finished artifact; nothing is simulated.

Endpoints: gated E12 held-out rows (results/e12_heldout.jsonl; a row whose reproduction gate failed is excluded
and reported). Curves: results/<run>/metrics.csv (16-window monitor; curve shape only) and dense_eval.csv
(in-loop E12 windows, robustness runs). Probes: report_n28.score (allclean mask, AUROC).
"""
import csv, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))
from report_n28 import score  # noqa: E402

LN2 = math.log(2)
_E12 = {}
for _l in open(f"{ROOT}/results/e12_heldout.jsonl"):
    _d = json.loads(_l); _E12[_d["tag"]] = _d
EXCLUDED = []


def e12(tag):
    """Held-out bits/base of a gated row, or None (missing or failed gate; failures are recorded)."""
    d = _E12.get(tag)
    if d is None:
        return None
    g = d.get("gate")
    if g is not None and not g.get("passed", False):
        EXCLUDED.append(tag); return None
    return d["heldout"]["bits_per_base"]


def e12_row(tag):
    return _E12.get(tag)


def arm_tags(fmt, seeds, ck="BEST"):
    return [fmt.format(s=s) + f"_{ck}" for s in seeds]


def _perwin(tag):
    w = json.load(open(f"{ROOT}/results/e12_perwin/{tag}.json"))["heldout"]
    return np.array(w["loss"]) / LN2, np.array([c[0][0] for c in w["coords"]])


def genome_ci(tags, ref_tags=None, nboot=10000, seed=0):
    """Mean held-out bits/base of an arm (or arm - reference) with a genome-cluster bootstrap 95% CI.
    Training seeds are resampled within each arm, genomes across windows (as scripts/analysis/lm_bootstrap.py)."""
    def mat(ts):
        ms, g = [], None
        for t in ts:
            if e12(t) is None:
                continue
            x, g = _perwin(t); ms.append(x)
        return np.stack(ms), g
    A, g = mat(tags)
    B = mat(ref_tags)[0] if ref_tags else None
    uniq = np.unique(g); members = [np.flatnonzero(g == u) for u in uniq]
    rng = np.random.default_rng(seed)
    est = A.mean() - (B.mean() if B is not None else 0.0)
    bs = []
    for _ in range(nboot):
        a = A[rng.integers(0, len(A), len(A))].mean(0)
        if B is not None:
            a = a - B[rng.integers(0, len(B), len(B))].mean(0)
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        bs.append(a[idx].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi, len(A)


def probe(task, name, pseed):
    r = score(task, name, pseed)
    if r is None:
        return None
    return 0.5 if r == "diverged" else r[0]


def probes(task, fmt, seeds, pseeds=(0, 1, 2)):
    """{training seed: [AUROC per available probe seed]} ; seeds=(None,) for an untrained model."""
    out = {}
    for s in seeds:
        name = fmt.format(s=s) if s is not None else fmt
        v = [(j, probe(task, name, j)) for j in pseeds]
        v = [(j, x) for j, x in v if x is not None]
        if v:
            out[s] = v
    return out


def run_dir(name):
    import glob
    hits = [d for d in glob.glob(f"{ROOT}/results/{name}_*locked") if os.path.isdir(d)]
    assert len(hits) == 1, (name, hits)
    return hits[0]


def monitor_curve(name):
    """(step, monitor bits/base) from metrics.csv. Monitor = 16 fixed windows; for curve shape only."""
    rows = list(csv.DictReader(open(f"{run_dir(name)}/metrics.csv")))
    s = np.array([int(r["step"]) for r in rows if r["val_loss"]])
    v = np.array([float(r["val_loss"]) for r in rows if r["val_loss"]]) / LN2
    return s, v


def monitor_ppl(name):
    rows = list(csv.DictReader(open(f"{run_dir(name)}/metrics.csv")))
    return (np.array([int(r["step"]) for r in rows if r["val_ppl"]]),
            np.array([float(r["val_ppl"]) for r in rows if r["val_ppl"]]))


def dense_curve(name):
    """(step, held-out bits/base) from dense_eval.csv; step -1 is the released model before its first update."""
    rows = list(csv.DictReader(open(f"{run_dir(name)}/dense_eval.csv")))
    return (np.array([int(r["step"]) for r in rows]), np.array([float(r["bits_per_base"]) for r in rows]))


def tseed(task, fmt, seeds, pseeds=(0, 1, 2)):
    """{training seed: (mean AUROC over its classifier seeds, [classifier seeds used])}; the training seed is the unit."""
    return {s: (float(np.mean([v for _, v in x])), [j for j, _ in x]) for s, x in probes(task, fmt, seeds, pseeds).items()}


def matched_diff(task, fmt, seeds, ref="evo2_pretrained", pseeds=(0, 1, 2)):
    """Per training seed s: mean over its classifier seeds j of AUROC(s, j) - AUROC(ref, j) (matched classifier seeds)."""
    out = {}
    for s, x in probes(task, fmt, seeds, pseeds).items():
        d = [v - probe(task, ref, j) for j, v in x if probe(task, ref, j) is not None]
        if d:
            out[s] = float(np.mean(d))
    return out


def e12_seeds(fmt, seeds, ck="BEST"):
    """{training seed: gated E12 bits/base}; failed gates are excluded (and recorded in EXCLUDED)."""
    out = {}
    for s in seeds:
        v = e12(fmt.format(s=s) + f"_{ck}")
        if v is not None:
            out[s] = v
    return out


def tci(vals, level=0.95):
    """(mean, lo, hi): t-based confidence interval of the mean of independent replicates (training seeds, or the
    classifier seeds of a single fixed model)."""
    from scipy import stats
    v = np.asarray(list(vals), float); m = v.mean()
    if len(v) < 2:
        return m, m, m
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def genome_diff_p(tags, ref_tags, nboot=10000, seed=0):
    """Two-sided genome-bootstrap p-value of mean(arm) - mean(ref) (same resampling as genome_ci): 2 x the smaller
    tail fraction of draws at or beyond 0, with the +1 correction; returns (estimate, lo, hi, p)."""
    def mat(ts):
        ms, g = [], None
        for t in ts:
            if e12(t) is None:
                continue
            x, g = _perwin(t); ms.append(x)
        return np.stack(ms), g
    A, g = mat(tags); B = mat(ref_tags)[0]
    uniq = np.unique(g); members = [np.flatnonzero(g == u) for u in uniq]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        a = A[rng.integers(0, len(A), len(A))].mean(0) - B[rng.integers(0, len(B), len(B))].mean(0)
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        bs.append(a[idx].mean())
    bs = np.array(bs)
    p = min(1.0, 2 * (min((bs >= 0).sum(), (bs <= 0).sum()) + 1) / (nboot + 1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return A.mean() - B.mean(), lo, hi, p


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
