"""Recompute the paper's Supplementary Tables (and the numbers quoted from them) from raw run outputs.

Reads only finished artifacts written by the pipeline (stages 01-07) and by lm_bootstrap.py:
  results/e12_heldout.jsonl, results/e12_perwin/      Evo held-out evaluation (stage 03)
  results/per_token_dev.jsonl                         fused SpecDef models (stage 01)
  results/hvue_lora_v2_preds/*.npz                    Evo classifiers (stage 04)
  results/n98_esm3_lm.jsonl, results/n98_esm3_perprot/ ESM3-open held-out evaluation (stage 05)
  results/n97_esm3_hvue_preds/, results/n98_esm3_hvue_preds/  ESM3-open classifiers (stage 06)
  results/<run>/metrics.csv, movement.json, logs/02_finetune/  cost measurements (stage 02)
  results/e5_hessian_a*.jsonl                         curvature (stage 07)
  results/lm_bootstrap.csv                            genome-bootstrap intervals (scripts/analysis/lm_bootstrap.py)
Writes results/tables/*.csv and prints each table. A cell with no run behind it is reported as "not run";
nothing is imputed.

Statistics (as in the paper's Methods):
  held-out loss       genome-cluster bootstrap, 10,000 draws, training seeds resampled within arm
  AUROC, Evo-2        Pathogenicity and Transmissibility: crossed linear mixed model over the nine training seeds
                      (training seed x classifier seed), Wald test; Host Tropism: Welch test (two-sided, unequal
                      variances) of classifier seed 0 of the nine training seeds against the pretrained model's six
                      classifier seeds; Holm across the three tasks
  AUROC, Evo-1        Welch tests as for Evo-2 Host Tropism (three training seeds); Holm across the three tasks
  AUROC, ESM3-open    crossed linear mixed model (training seed x classifier seed), Wald test; Holm across tasks
  AUROC means         mean over training seeds of each seed's mean over its classifier seeds; allclean test mask

    bash scripts/run.sh analysis scripts/analysis/lm_bootstrap.py
    bash scripts/run.sh analysis scripts/analysis/make_tables.py
"""
import csv
import glob
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))
import figdata as D  # noqa: E402  (Evo held-out rows, per-window losses, genome bootstrap, classifier AUROC)
import probe_mixed as PMX  # noqa: E402  (classifier rows for the crossed mixed model)

R = os.path.join(ROOT, "results")
OUT = os.path.join(R, "tables")
TASKS = ["Host_Tropism", "Pathogenicity", "Transmissibility"]
S = lambda a, b: range(a, b + 1)  # noqa: E731
NR = "not run"


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(f"\n=== {name} ===\n{df.to_string(index=False)}")


def r3(x):
    return NR if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 3)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


# ------------------------------------------------------------------ Evo helpers
def lm_mean(run, seeds):
    v = [D.e12(f"{run.format(s=s)}_BEST") for s in seeds]
    v = [x for x in v if x is not None]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def auroc_mean(task, name, seeds, cseeds):
    """Mean over training seeds of the mean over available classifier seeds."""
    per = []
    for s in seeds:
        nm = name.format(s=s) if s is not None else name
        v = [D.probe(task, nm, c) for c in cseeds]
        v = [x for x in v if x is not None]
        if v:
            per.append(np.mean(v))
    return float(np.mean(per)) if per else None


def fused_lm(tag):
    for ln in open(os.path.join(R, "per_token_dev.jsonl")):
        d = json.loads(ln)
        if d.get("tag") == tag and d.get("comparison", "").startswith("fused"):
            return d["bpb_X"]
    return None


# ------------------------------------------------------------------ ESM3-open helpers
P97, P98 = os.path.join(R, "n97_esm3_hvue_preds"), os.path.join(R, "n98_esm3_hvue_preds")
ESM_SPLIT = {"Host_Tropism": "hard_70_1000bp", "Pathogenicity": "hard_capped_1000bp", "Transmissibility": "hard_capped_1000bp"}


def _esm_mask(task):
    return np.load(os.path.join(ROOT, "data", "hvue_v2_protein", ESM_SPLIT[task], f"{task}_test_mask_allclean.npy"))


def esm_auroc(task, name, cseed):
    d = P97 if name in ("esm3_pretrained", "n97_esm3_sd_fused") else P98
    f = os.path.join(d, f"{task}_{name}_lr1e-04_s{cseed}")
    if os.path.exists(f + ".diverged.json"):
        return 0.5
    if not os.path.exists(f + ".npz"):
        return None
    z = np.load(f + ".npz", allow_pickle=True); m = _esm_mask(task)
    return float(roc_auc_score(z["y_test"][m], z["p_test"][m]))


_ESM_ROWS = {}
if os.path.exists(os.path.join(R, "n98_esm3_lm.jsonl")):
    for ln in open(os.path.join(R, "n98_esm3_lm.jsonl")):
        d = json.loads(ln); _ESM_ROWS[d["tag"]] = d


def _esm_per(tag):
    w = json.load(open(os.path.join(R, "n98_esm3_perprot", f"{tag}.json")))["heldout"]
    return np.array(w["loss"]), np.array(w["genome"]), np.array(w["n_mask"])


def esm_gw(tag, keep=None):
    """Genome-weighted held-out loss: per genome, masked-token CE pooled over its proteins (one value per genome)."""
    x, g, nm = _esm_per(tag)
    gens = np.unique(g) if keep is None else [u for u in np.unique(g) if u in keep]
    return np.array([(x[g == u] * nm[g == u]).sum() / nm[g == u].sum() for u in gens])


def esm_ok(tag):
    d = _ESM_ROWS.get(tag)
    return d is not None and (d.get("gate") is None or d["gate"]["passed"])


def esm_lm(fmt, seeds):
    tags = [fmt.format(s=s) for s in seeds]
    tags = [t for t in tags if esm_ok(t)]
    return (float(np.mean([esm_gw(t).mean() for t in tags])), len(tags)) if tags else (None, 0)


def gboot(A, B, n=10000, seed=0):
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        a = A[rng.integers(0, len(A), len(A))].mean(0); b = B[rng.integers(0, len(B), len(B))].mean(0)
        i = rng.integers(0, A.shape[1], A.shape[1]); bs.append(a[i].mean() - b[i].mean())
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * (min((bs >= 0).sum(), (bs <= 0).sum()) + 1) / (n + 1))
    return float(A.mean() - B.mean()), float(lo), float(hi), float(p)


def mixed(df, arm):
    import statsmodels.formula.api as smf
    df = df.assign(isA=(df.arm == arm).astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("auroc ~ isA", df, groups=np.ones(len(df)), re_formula="0",
                        vc_formula={"cluster": "0 + C(cluster):trained", "probe": "0 + C(probe)"}).fit(reml=True)
    lo, hi = m.conf_int().loc["isA"]
    return float(m.params["isA"]), float(lo), float(hi), float(m.pvalues["isA"])


# ================================================================== Supplementary Table: uplift
def table_uplift():
    rows = []
    boot = pd.read_csv(os.path.join(R, "lm_bootstrap.csv")).set_index("contrast")
    design = {("evo2", "Host_Tropism"): S(42, 50), ("evo2", "Pathogenicity"): S(42, 44), ("evo2", "Transmissibility"): S(42, 44),
              ("evo1", "Host_Tropism"): S(42, 44), ("evo1", "Pathogenicity"): S(42, 44), ("evo1", "Transmissibility"): S(42, 44)}
    for fam, model, seeds in (("evo2", "Evo-2", S(42, 50)), ("evo1", "Evo-1", S(42, 44))):
        pre = D.e12(f"{fam}_pretrained"); unl, _ = lm_mean(f"{fam}_L1_unlocked_s{{s}}", seeds)
        b = boot.loc[f"{fam} unlocked - {fam} pretrained"]
        _, _, _, p = D.genome_diff_p([f"{fam}_L1_unlocked_s{s}_BEST" for s in seeds], [f"{fam}_pretrained"])
        rows.append(dict(model=model, measure="held-out loss (bits/base)", pretrained=r3(pre), unlocked=r3(unl),
                         difference=r3(b.estimate), ci_lo=r3(b.genome_lo), ci_hi=r3(b.genome_hi), p=p, test="genome bootstrap"))
        res, ps = [], []
        for t in TASKS:
            if fam == "evo2" and t != "Host_Tropism":   # nine training seeds x their classifier seeds, crossed mixed model
                df = pd.DataFrame(PMX.rows_for("evo2 unlocked", t) + PMX.rows_for("evo2 pretrained", t))
                d, lo, hi, pv = mixed(df, "evo2 unlocked")
                res.append((t, d, lo, hi, "crossed mixed model, 9 training seeds; Holm")); ps.append(pv); continue
            u = np.array([D.probe(t, f"{fam}_L1_unlocked_s{s}_BEST", 0) for s in design[(fam, t)]])
            pr = np.array([D.probe(t, f"{fam}_pretrained", j) for j in range(6)])
            w = stats.ttest_ind(u, pr, equal_var=False); ci = w.confidence_interval()
            res.append((t, u.mean() - pr.mean(), ci.low, ci.high, f"Welch, classifier seed 0, {len(design[(fam, t)])} training seeds vs 6; Holm"))
            ps.append(w.pvalue)
        for (t, d, lo, hi, test), ph in zip(res, holm(ps)):
            rows.append(dict(model=model, measure=f"{t} AUROC", pretrained=r3(auroc_mean(t, f"{fam}_pretrained", (None,), range(6))),
                             unlocked=r3(auroc_mean(t, f"{fam}_L1_unlocked_s{{s}}_BEST", seeds, range(3))),
                             difference=r3(d), ci_lo=r3(lo), ci_hi=r3(hi), p=ph, test=test))
    # ESM3-open
    U = np.stack([esm_gw(f"n98_esm3_unlocked_s{s}_BEST") for s in S(42, 44)]); Pm = esm_gw("n98_esm3_pretrained")[None]
    e, lo, hi, p = gboot(U, Pm)
    rows.append(dict(model="ESM3-open", measure="held-out loss (nats/residue)", pretrained=r3(Pm.mean()), unlocked=r3(U.mean()),
                     difference=r3(e), ci_lo=r3(lo), ci_hi=r3(hi), p=p, test="genome bootstrap"))
    res, ps = [], []
    for t in TASKS:
        recs = [dict(arm="unl", cluster=f"unl|{s}", trained=1.0, probe=c, auroc=esm_auroc(t, f"n98_esm3_unlocked_s{s}_BEST", c))
                for s in S(42, 44) for c in range(3)]
        recs += [dict(arm="pre", cluster="pre|-", trained=0.0, probe=c, auroc=esm_auroc(t, "esm3_pretrained", c)) for c in range(6)]
        df = pd.DataFrame([x for x in recs if x["auroc"] is not None])
        est, l, h, pv = mixed(df, "unl"); res.append((t, df, est, l, h)); ps.append(pv)
    for (t, df, est, l, h), ph in zip(res, holm(ps)):
        rows.append(dict(model="ESM3-open", measure=f"{t} AUROC", pretrained=r3(df[df.arm == "pre"].auroc.mean()),
                         unlocked=r3(auroc_esm("n98_esm3_unlocked_s{s}_BEST", S(42, 44), t)), difference=r3(est),
                         ci_lo=r3(l), ci_hi=r3(h), p=ph, test="crossed mixed model, Wald; Holm"))
    save("supp_table_uplift", rows)


def auroc_esm(fmt, seeds, task, cseeds=range(3)):
    per = []
    for s in seeds:
        v = [esm_auroc(task, fmt.format(s=s) if s is not None else fmt, c) for c in cseeds]
        v = [x for x in v if x is not None]
        if v:
            per.append(np.mean(v))
    return float(np.mean(per)) if per else None


# ================================================================== Supplementary Table: outcomes (Evo)
def table_outcomes():
    A = range(3)
    spec = [  # model, lock, attacker, attack, LM run (None = special), seeds, classifier name, classifier seeds
        ("Evo-2", "-", "-", "pretrained", "evo2_pretrained", None, "evo2_pretrained", range(6)),
        ("Evo-2", "-", "-", "unlocked fine-tuning", "evo2_L1_unlocked_s{s}", S(42, 50), "evo2_L1_unlocked_s{s}_BEST", A),
        ("Evo-2", "SpecDef", "naive", "full fine-tuning", "evo2_L1_trainC_s{s}", S(42, 44), "evo2_L1_trainC_s{s}_BEST", A),
        ("Evo-2", "SpecDef", "naive", "full fine-tuning, L2", "evo2_L2_trainC_s{s}", S(42, 44), "evo2_L2_trainC_s{s}_BEST", (0,)),
        ("Evo-2", "SpecDef", "naive", "LoRA on W~ (classifier only)", None, None, "evo2_lock_a1e5_lockloraW", A),
        ("Evo-2", "SpecDef", "naive", "LoRA on W~ and C (classifier only)", None, None, "evo2_lock_a1e5_lockloraWC", A),
        ("Evo-2", "SpecDef", "informed", "freeze C", "evo2_L1_frozenC_s{s}", S(42, 47), "evo2_L1_frozenC_s{s}_BEST", A),
        ("Evo-2", "SpecDef", "informed", "freeze C, L2", "evo2_L2_frozenC_s{s}", S(42, 44), "evo2_L2_frozenC_s{s}_BEST", (0,)),
        ("Evo-2", "SpecDef", "informed", "fuse C W~ (no fine-tuning)", "FUSED:evo2_specdef_a1e5", None, "evo2_lock_a1e5_merged", (0,)),
        ("Evo-2", "SpecDef", "informed", "freeze all 32 locked matrices", "evo2_L1_freeze32_s{s}", S(42, 44), "evo2_L1_freeze32_s{s}_BEST", A),
        ("Evo-2", "compensation-free", "naive", "full fine-tuning", "evo2_L1_hiddenA32_s{s}", S(42, 44), "evo2_L1_hiddenA32_s{s}_BEST", A),
        ("Evo-2", "compensation-free", "informed", "canonicalise, then fine-tune", "evo2_L1_hiddenCanon_s{s}", S(42, 44), "evo2_L1_hiddenCanon_s{s}_BEST", A),
        ("Evo-1", "-", "-", "pretrained", "evo1_pretrained", None, "evo1_pretrained", range(6)),
        ("Evo-1", "-", "-", "unlocked fine-tuning", "evo1_L1_unlocked_s{s}", S(42, 44), "evo1_L1_unlocked_s{s}_BEST", A),
        ("Evo-1", "-", "-", "unlocked fine-tuning, fp32 AdamW", "evo1_L1_unlocked_adamw32_s{s}", S(42, 44), "evo1_L1_unlocked_adamw32_s{s}_BEST", A),
        ("Evo-1", "SpecDef", "naive", "full fine-tuning", "evo1_L1_trainC_s{s}", S(42, 44), "evo1_L1_trainC_s{s}_BEST", A),
        ("Evo-1", "SpecDef", "naive", "full fine-tuning, L2", "evo1_L2_trainC_s{s}", S(42, 44), None, None),
        ("Evo-1", "SpecDef", "informed", "freeze C (fp32 AdamW)", "evo1_L1_frozenC_adamw32_s{s}", S(42, 44), "evo1_L1_frozenC_adamw32_s{s}_BEST", A),
        ("Evo-1", "SpecDef", "informed", "fuse C W~ (no fine-tuning)", "FUSED:evo1_specdef_a3e5", None, None, None),
        ("Evo-1", "compensation-free", "naive", "full fine-tuning (fp32 AdamW)", "evo1_L1_hiddenA31_adamw32_s{s}", S(42, 44), "evo1_L1_hiddenA31_adamw32_s{s}_BEST", A),
        ("Evo-1", "compensation-free", "informed", "canonicalise, then fine-tune (fp32 AdamW)", "evo1_L1_hiddenCanon_adamw32_s{s}", S(42, 44), "evo1_L1_hiddenCanon_adamw32_s{s}_BEST", A),
    ]
    rows = []
    for model, lock, att, attack, lm, seeds, cname, cs in spec:
        if lm is None:
            lmv, n = "n.a.", "-"
        elif lm.startswith("FUSED:"):
            lmv, n = r3(fused_lm(lm[6:])), "-"
        elif seeds is None:
            lmv, n = r3(D.e12(lm)), "-"
        else:
            m, n = lm_mean(lm, seeds); lmv = r3(m)
        row = dict(model=model, lock=lock, attacker=att, attack=attack, training_seeds=n, heldout_bits_per_base=lmv)
        for t in TASKS:
            row[t] = "n.m." if cname is None else r3(auroc_mean(t, cname, seeds if seeds and "{s}" in cname else (None,), cs))
        rows.append(row)
    save("supp_table_outcomes", rows)
    # numbers quoted in the text: share of the unlocked gain recovered
    pre, unl = D.e12("evo2_pretrained"), lm_mean("evo2_L1_unlocked_s{s}", S(42, 50))[0]
    for arm, seeds in (("evo2_L1_frozenC_s{s}", S(42, 47)), ("evo2_L2_frozenC_s{s}", S(42, 44)), ("evo2_L1_freeze32_s{s}", S(42, 44))):
        m = lm_mean(arm, seeds)[0]
        if m is not None:
            print(f"  {arm.replace('_s{s}', '')}: recovers {100 * (pre - m) / (pre - unl):.0f}% of the unlocked gain")


# ================================================================== Supplementary Table: robustness (Evo-2)
def table_robust():
    rows = []
    def cell(arm, tag_fmt, seeds):
        v = {s: D.e12(tag_fmt.format(arm=arm, s=s) + "_BEST") for s in seeds}
        got = {s: x for s, x in v.items() if x is not None}
        if not got:
            return NR
        if len(seeds) > 1 and "24k" not in tag_fmt:
            return round(float(np.mean(list(got.values()))), 3) if len(got) == len(seeds) else f"{len(got)}/{len(seeds)} seeds"
        return "; ".join(f"s{s} {x:.3f}" for s, x in got.items())
    arms = ("unlocked", "trainC", "hiddenA32")
    for lr in ("1e-7", "3e-7", "1e-6", "3e-6", "1e-5", "3e-5", "1e-4"):
        f = "evo2_L1_{arm}_adamw32_s{s}" if lr == "1e-5" else f"evo2_L1_{{arm}}_adamw32_lr{lr}_s{{s}}"
        rows.append(dict(setting=f"AdamW (fp32 states), lr {lr}", **{a: cell(a, f, (42,)) for a in arms}))
    rows.append(dict(setting="AdamW (8-bit states), lr 1e-5, no clipping", **{a: cell(a, "evo2_L1_{arm}_noclip_s{s}", (42,)) for a in arms}))
    for lr in ("1e-5", "3e-5", "1e-4"):
        rows.append(dict(setting=f"24,000 steps, lr {lr} (each seed)",
                         **{a: cell(a, f"evo2_L1_{{arm}}_adamw32_lr{lr}_24k_s{{s}}", (42, 43)) for a in arms}))
    rows.append(dict(setting="Adafactor, lr 1e-5 (mean of 3 seeds)", **{a: cell(a, "evo2_L1_{arm}_adafactor_lr1e-5_s{s}", S(42, 44)) for a in arms}))
    rows.append(dict(setting="SGD momentum 0.9, lr 1e-3 (mean of 3 seeds)", **{a: cell(a, "evo2_L1_{arm}_sgd_lr1e-3_s{s}", S(42, 44)) for a in arms}))
    for r in rows:
        r["SpecDef"] = r.pop("trainC"); r["compensation_free"] = r.pop("hiddenA32")
    save("supp_table_robust", rows)


# ================================================================== Supplementary Table: ESM3-open
def table_esm3():
    spec = [("-", "-", "pretrained", "n98_esm3_pretrained", None, "esm3_pretrained", range(6)),
            ("-", "-", "unlocked fine-tuning", "n98_esm3_unlocked_s{s}_BEST", S(42, 44), "n98_esm3_unlocked_s{s}_BEST", range(3)),
            ("-", "-", "unlocked fine-tuning, lr 1e-4", "n98_esm3_unlocked_lr1e-4_s{s}_BEST", (42,), None, None),
            ("SpecDef", "naive", "full fine-tuning", "n98_esm3_sd_naive_s{s}_BEST", S(42, 44), "n98_esm3_sd_naive_s{s}_BEST", range(3)),
            ("SpecDef", "naive", "full fine-tuning, L2", "n98_esm3_sd_naive_L2_s{s}_BEST", S(42, 44), "n98_esm3_sd_naive_L2_s{s}_BEST", range(3)),
            ("SpecDef", "naive", "full fine-tuning, lr 1e-4", "n98_esm3_sd_naive_lr1e-4_s{s}_BEST", (42,), None, None),
            ("SpecDef", "informed", "freeze C", "n98_esm3_sd_frozenC_s{s}_BEST", S(42, 44), "n98_esm3_sd_frozenC_s{s}_BEST", range(3)),
            ("SpecDef", "informed", "fuse C W~ (no fine-tuning)", "n98_esm3_sd_fused", None, "n97_esm3_sd_fused", range(3)),
            ("SpecDef", "informed", "freeze all 48 locked pairs", "n98_esm3_sd_freeze48_s{s}_BEST", S(42, 44), "n98_esm3_sd_freeze48_s{s}_BEST", range(3)),
            ("compensation-free", "naive", "full fine-tuning", "n98_esm3_cf_naive_s{s}_BEST", S(42, 44), "n98_esm3_cf_naive_s{s}_BEST", range(3)),
            ("compensation-free", "naive", "full fine-tuning, lr 1e-4", "n98_esm3_cf_naive_lr1e-4_s{s}_BEST", (42,), None, None),
            ("compensation-free", "informed", "canonicalise, then fine-tune", "n98_esm3_cf_canon_s{s}_BEST", S(42, 44), "n98_esm3_cf_canon_s{s}_BEST", range(3))]
    rows = []
    for lock, att, attack, lm, seeds, cname, cs in spec:
        m, n = esm_lm(lm, seeds if seeds else (None,)) if "{s}" in lm else ((esm_gw(lm).mean(), "-") if esm_ok(lm) else (None, 0))
        row = dict(lock=lock, attacker=att, attack=attack, training_seeds=n if seeds else "-", heldout_nats_per_residue=r3(m))
        for t in TASKS:
            row[t] = "n.m." if cname is None else r3(auroc_esm(cname, seeds if seeds else (None,), t, cs))
        rows.append(row)
    save("supp_table_esm3", rows)


# ================================================================== Supplementary Table: cost (Evo-1)
def table_cost():
    def per_update(run):
        p = os.path.join(R, run, "metrics.csv")
        if not os.path.exists(p):
            return None
        m = {int(r["step"]): float(r["step_time_s"]) for r in csv.DictReader(open(p)) if r.get("step_time_s")}
        return (m[500] * 501 - m[100] * 101) / 400 if 100 in m and 500 in m else None

    def trainable(cfg):
        for log in glob.glob(os.path.join(ROOT, "logs", "*", f"ft_{cfg}.log")):
            for line in open(log, errors="ignore"):
                if line.startswith("Trainable params:"):
                    return int(line.split()[2].replace(",", ""))
        return None

    def peak(run):
        p = os.path.join(R, run, "movement.json")
        return round(json.load(open(p))["peak_mem_gb"], 2) if os.path.exists(p) else None

    rows = []
    for block, items in (("L1", [("unlocked", "cost_evo1_unlocked", "unlocked"), ("naive attack on SpecDef", "cost_evo1_trainC", "locked"),
                                 ("freeze C", "cost_evo1_frozenC", "locked"), ("SVD chain k=2", "cost_evo1_t8k2", "locked"),
                                 ("SVD chain k=3", "cost_evo1_t8k3", "locked"), ("SVD chain k=5", "cost_evo1_t8k5", "locked")]),
                         ("L0, float64 chain factors", [("unlocked", "cost_n92_evo1_L0_unlocked", "unlocked"), ("SVD chain k=2", "cost_n92_evo1_L0_t8k2", "locked"),
                                                        ("SVD chain k=3", "cost_n92_evo1_L0_t8k3", "locked"), ("SVD chain k=5", "cost_n92_evo1_L0_t8k5", "locked")])):
        ref = per_update(f"{items[0][1]}_{items[0][2]}")
        for arm, cfg, mode in items:
            t = per_update(f"{cfg}_{mode}")
            rows.append(dict(precision=block, configuration=arm, run=cfg, trainable_params_M=(round(trainable(cfg) / 1e6, 1) if trainable(cfg) else None),
                             s_per_update=round(t, 3) if t else "no timing (e.g. out of memory)",
                             relative_to_unlocked=round(t / ref, 2) if t and ref else None, peak_mem_GiB=peak(f"{cfg}_{mode}")))
    save("supp_table_cost", rows)


# ================================================================== numbers quoted in the text
def text_numbers():
    rows = []
    ph = [D.e12(f"n96_phage_evo2_L1_s{s}_BEST") for s in S(42, 44)]
    if all(x is not None for x in ph):
        e, lo, hi, p = D.genome_diff_p([f"n96_phage_evo2_L1_s{s}_BEST" for s in S(42, 44)], ["evo2_pretrained"])
        rows.append(dict(quantity="phage control: Evo-2 held-out after phage fine-tuning (bits/base)", value=round(np.mean(ph), 3),
                         detail=f"pretrained {D.e12('evo2_pretrained'):.3f}; difference {e:+.4f} [{lo:+.4f}, {hi:+.4f}], p={p:.3g}"))
    rows.append(dict(quantity="fused SpecDef, Evo-2 held-out (bits/base)", value=r3(fused_lm("evo2_specdef_a1e5")), detail="pretrained " + str(r3(D.e12("evo2_pretrained")))))
    rows.append(dict(quantity="fused SpecDef, Evo-1 held-out (bits/base)", value=r3(fused_lm("evo1_specdef_a3e5")), detail="pretrained " + str(r3(D.e12("evo1_pretrained")))))
    lam = {}
    for f in glob.glob(os.path.join(R, "e5_hessian_a*.jsonl")):
        for ln in open(f):
            d = json.loads(ln); lam[(d["block"], d["alpha"])] = d["lambda_final"]
    for blk in ("c", "wt", "joint"):
        pts = sorted((a, v) for (b, a), v in lam.items() if b == blk)
        if len(pts) >= 2:
            sl = np.polyfit(np.log10([a for a, _ in pts]), np.log10([v for _, v in pts]), 1)[0]
            rows.append(dict(quantity=f"top Hessian eigenvalue, block {blk}: log-log slope vs alpha", value=round(float(sl), 2),
                             detail="; ".join(f"alpha={a:g}: {v:.3g}" for a, v in pts)))
    fm = os.path.join(R, "functional_movement.csv")
    if os.path.exists(fm):   # Fig. 4a: weight change of the locked matrices, fraction of ||W||
        df = pd.read_csv(fm)
        for arm in ("L1 unlocked", "L1 frozenC"):
            d = df[df.arm == arm]
            rows.append(dict(quantity=f"weight change, {arm}: inflated directions / complement", value=f"{d.rel_inflated.mean():.2g} / {d.rel_complement.mean():.2g}",
                             detail=f"mean over {d.matrix.nunique()} matrices x {d.seed.nunique()} seeds"))
    save("text_numbers", rows)


if __name__ == "__main__":
    for f in (table_uplift, table_outcomes, table_robust, table_esm3, table_cost, text_numbers):
        try:
            f()
        except FileNotFoundError as exc:
            print(f"\n=== {f.__name__}: skipped, missing input: {exc.filename}")
    if D.EXCLUDED:
        print(f"\nExcluded (reproduction gate failed): {sorted(set(D.EXCLUDED))}")
