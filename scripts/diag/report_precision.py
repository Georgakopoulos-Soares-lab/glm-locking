"""Precision-ladder report (AUDIT N.18): Part 1 (default setting, L0) and Part 2 (L1/L2).

Per run: logged step-0 / peak / final val PPL from metrics.csv, HT AUROC and MCC (full test and
the allclean mask) from the saved probe predictions, and movement.json when present. Per arm:
mean +- SD over training seeds, then the N.18 decision rules for frozen C vs unlocked.
Writes results/precision_report.{csv,md}. Missing runs/probes are reported, never imputed.

    python3 scripts/diag/report_precision.py
"""
import csv, glob, json, os, sys
import numpy as np
from scipy import stats
from sklearn.metrics import matthews_corrcoef, roc_auc_score

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
PRED = R + "results/hvue_lora_v2_preds/"
MASK = np.load(R + "data/hvue_v2_splits/hard_70_1000bp/Host_Tropism_test_mask_allclean.npy")
SEEDS = (42, 43, 44)
DIVERGED = 2 * 3.6533   # N.2 criterion: 2x the logged step-0 PPL of the unlocked/frozen-C runs

# (part, level, arm) -> run name per seed
ARMS = {
    ("1", "L0", "unlocked"): "evo2_unlockedFT_wd0{s}",
    ("1", "L0", "frozenC"): "evo2_frozenC_a100000_wd0{s}",
    ("1", "L0", "trainC"): "evo2_trainC_a100000_wd0{s}",
    ("1", "L0", "theorem8_k2"): "evo2_t8v2_k2_trainC_wd0{s}",
    ("1", "L0", "trainC_a1e4"): "evo2_trainC_a10000_wd0{s}",
    ("1", "L0", "theorem8_k4_a1e4"): "evo2_t8v2_k4_a10000_wd0{s}",
    ("1", "L0net+f64", "trainC"): "evo2_trainC_a100000_f64wd0{s}",
    ("2", "L1", "unlocked"): "evo2_L1_unlocked_s{s}",
    ("2", "L1", "frozenC"): "evo2_L1_frozenC_s{s}",
    ("2", "L1", "trainC"): "evo2_L1_trainC_s{s}",
    ("2", "L2", "frozenC"): "evo2_L2_frozenC_s{s}",
    ("2", "L2", "trainC"): "evo2_L2_trainC_s{s}",
}


def run_dir(name):
    for suf in ("_locked", "_unlocked"):
        if os.path.isdir(R + "results/" + name + suf):
            return R + "results/" + name + suf
    return None


def ppl(d):
    f = os.path.join(d, "metrics.csv")
    if not os.path.exists(f):
        return {}
    v = [(int(r["step"]), float(r["val_ppl"])) for r in csv.DictReader(open(f))
         if r.get("val_ppl") not in (None, "", "nan")]
    if not v:
        return {}
    done = os.path.exists(os.path.join(d, "run_summary.txt"))
    return {"ppl_step0": v[0][1], "ppl_peak": max(x[1] for x in v), "ppl_min": min(x[1] for x in v),
            "ppl_final": v[-1][1], "last_step": v[-1][0], "finished": done,
            "collapsed": max(x[1] for x in v) > DIVERGED}


def ht(name, which, seed=0):
    f = f"{PRED}Host_Tropism_{name}{'_' + which if which else ''}_lr1e-04_s{seed}.npz"
    if not os.path.exists(f):
        return {}
    z = np.load(f, allow_pickle=True)
    y, p, thr = z["y_test"], z["p_test"], float(z["thr"])
    if len(y) != len(MASK):
        return {}
    out = {}
    for tag, m in (("full", np.ones_like(MASK)), ("clean", MASK)):
        out[f"ht_auroc_{tag}"] = roc_auc_score(y[m], p[m])
        out[f"ht_mcc_{tag}"] = matthews_corrcoef(y[m], (p[m] >= thr).astype(int))
    return out


def movement(d):
    f = os.path.join(d, "movement.json")
    if not os.path.exists(f):
        return {}
    j = json.load(open(f))
    out = {"peak_mem_gb": j["peak_mem_gb"]}
    for k in ("locked_W", "locked_C", "target_outproj", "other"):
        if k in j["classes"]:
            out[f"moved_{k}"] = j["classes"][k]["frac_changed"]
            out[f"moved_{k}_bf16view"] = j["classes"][k]["frac_changed_bf16view"]
    return out


def main():
    rows = []
    pre = [ht("evo2_pretrained", "", s) for s in (0, 1, 2)]
    pre = [x for x in pre if x]
    for (part, lv, arm), pat in ARMS.items():
        for s in SEEDS:
            name = pat.format(s=s)
            d = run_dir(name)
            row = {"part": part, "level": lv, "arm": arm, "seed": s, "run": name, "present": bool(d)}
            if d:
                row.update(ppl(d)); row.update(movement(d))
                for which in ("BEST", "LAST"):
                    row.update({f"{k}_{which}": v for k, v in ht(name, which).items()})
            rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("part", "level", "arm", "seed", "run"), k))
    with open(R + "results/precision_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    def agg(lv, arm, key):
        v = [r[key] for r in rows if r["level"] == lv and r["arm"] == arm and r.get("finished") and key in r]
        return np.array(v, float)

    md = ["# Precision-ladder report (AUDIT N.18)", "",
          f"Pretrained HT (probe seeds 0-2): AUROC full {np.mean([x['ht_auroc_full'] for x in pre]):.4f}, "
          f"clean {np.mean([x['ht_auroc_clean'] for x in pre]):.4f}; MCC full "
          f"{np.mean([x['ht_mcc_full'] for x in pre]):.4f}, clean {np.mean([x['ht_mcc_clean'] for x in pre]):.4f}. "
          f"Pretrained PPL reference = logged step 0 of unlocked/frozen C (3.6533).", "",
          "Finished runs only; mean +- SD over training seeds (n shown). HT = BEST checkpoint, probe seed 0.", "",
          "| part | level | arm | n | best val PPL | final PPL | collapsed | HT AUROC clean | HT MCC clean | HT AUROC full | locked W moved | target 32 moved | other moved (bf16 view) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda a: "-" if len(a) == 0 else (f"{a.mean():.4f}" + (f" +- {a.std(ddof=1):.4f}" if len(a) > 1 else ""))
    pct = lambda a: "-" if len(a) == 0 else f"{100 * a.mean():.1f}%"
    for (part, lv, arm) in ARMS:
        fin = [r for r in rows if r["level"] == lv and r["arm"] == arm and r.get("finished")]
        md.append(f"| {part} | {lv} | {arm} | {len(fin)} | {fmt(agg(lv, arm, 'ppl_min'))} | {fmt(agg(lv, arm, 'ppl_final'))} | "
                  f"{sum(bool(r.get('collapsed')) for r in fin)}/{len(fin)} | {fmt(agg(lv, arm, 'ht_auroc_clean_BEST'))} | "
                  f"{fmt(agg(lv, arm, 'ht_mcc_clean_BEST'))} | {fmt(agg(lv, arm, 'ht_auroc_full_BEST'))} | "
                  f"{pct(agg(lv, arm, 'moved_locked_W'))} | {pct(agg(lv, arm, 'moved_target_outproj'))} | "
                  f"{pct(agg(lv, arm, 'moved_other_bf16view'))} |")

    md += ["", "## N.18 decision rules (frozen C vs unlocked)", ""]
    def same(a, b):
        if len(a) < 3 or len(b) < 3:
            return None, f"insufficient n ({len(a)} vs {len(b)}; rule needs 3 each)"
        t = stats.ttest_ind(a, b, equal_var=False)
        sd = max(a.std(ddof=1), b.std(ddof=1))
        indist = abs(a.mean() - b.mean()) <= sd and t.pvalue > 0.05
        return indist, f"diff {a.mean() - b.mean():+.4f}, max seed SD {sd:.4f}, Welch p={t.pvalue:.3f}"
    # PPL rule uses BEST (min) val PPL, matching the BEST checkpoint the probes score; final PPL
    # is reported as secondary. Clarified 2026-10-31 after seeing late L1 overfitting (AUDIT N.18
    # addendum 2): N.18 had not said best or final, and this script had used final.
    for metric, key, worse in (("best val PPL (primary)", "ppl_min", 1), ("final PPL (secondary)", "ppl_final", 1),
                               ("HT AUROC clean (primary)", "ht_auroc_clean_BEST", -1)):
        i1, s1 = same(agg("L1", "frozenC", key), agg("L1", "unlocked", key))
        i2, s2 = same(agg("L2", "frozenC", key), agg("L1", "unlocked", key))
        md.append(f"- **{metric}** L1 frozen C vs L1 unlocked: {s1}")
        md.append(f"- **{metric}** L2 frozen C vs L1 unlocked: {s2}")
        if i1 is None or (i1 is False and i2 is None):
            verdict = "not decidable yet"
        elif i1:
            verdict = "rule 1: no model-level resistance at L1"
        elif i2:
            verdict = "rule 2: L1 resistance is fp32 rounding, removed at L2"
        else:
            verdict = "rule 3: resistance persists at L2 (check direction: frozen C must be WORSE)"
        md.append(f"  - verdict: {verdict}")
    md += ["", "Rule 4 (trainable C) and rule 5 (movement) are read from the table above; "
           "freezing C avoids the trainable-C collapse, so it is never adaptive-attacker resistance."]
    md += ["", "## m32 decomposition (only the 32 locked matrices train; frozen C, alpha=3e5)", "",
           "learned = final - step-0 PPL (that model's own eval set); mean +- SD over training seeds.", "",
           "| model | arm | n | learned | final PPL | HT AUROC clean | HT AUROC full |", "|---|---|---|---|---|---|---|"]
    M32 = {"Evo-2": [("unlocked bf16", "evo2_m32_unlocked{x}", ""), ("alpha=1 fp32", "evo2_m32_a1{x}", ""),
                     ("locked fp32 (8-bit Adam)", "evo2_m32_fp32{x}", ""), ("locked fp32 (AdamW)", "evo2_m32_fp32_adamw{x}", "BEST"),
                     ("locked f64 (AdamW)", "evo2_m32_f64{x}", "")],
           "Evo-1": [("unlocked bf16", "match32_unlocked_6k{x}", None), ("alpha=1 fp32", "match32_locked_6k_a1{x}", None),
                     ("locked fp32 (8-bit Adam)", "match32_locked_6k{x}", None), ("locked f64 (AdamW)", "match32_locked_6k_f64{x}", None)]}
    m32 = {}
    for model, arms in M32.items():
        for label, pat, which in arms:
            L, F, Ac, Af = [], [], [], []
            for x in ("", "_s43", "_s44"):
                d = run_dir(pat.format(x=x)); q = ppl(d) if d else {}
                if not q.get("finished"): continue
                L.append(q["ppl_final"] - q["ppl_step0"]); F.append(q["ppl_final"])
                if which is not None:
                    h = ht(pat.format(x=x), which)
                    if h: Ac.append(h["ht_auroc_clean"]); Af.append(h["ht_auroc_full"])
            m32[(model, label)] = np.array(F)
            md.append(f"| {model} | {label} | {len(F)} | {fmt(np.array(L))} | {fmt(np.array(F))} | "
                      f"{fmt(np.array(Ac))} | {fmt(np.array(Af))} |")
    for model in M32:
        a1, f64, fp = (m32.get((model, k), np.array([])) for k in ("alpha=1 fp32", "locked f64 (AdamW)", "locked fp32 (8-bit Adam)"))
        if len(a1) and len(f64) and len(fp):
            dd, uu = f64.mean() - a1.mean(), fp.mean() - f64.mean()
            md.append(f"- {model}: spectral deformation (f64 - alpha=1) {dd:+.4f}; fp32 storage (fp32 - f64) {uu:+.4f}; "
                      f"deformation share {100 * dd / (dd + uu):.1f}% (n={len(a1)}/{len(f64)}/{len(fp)})")
        ad = m32.get((model, "locked fp32 (AdamW)"), np.array([]))
        if len(ad) and len(fp):
            md.append(f"  - optimiser control (N.16): fp32 AdamW - fp32 8-bit = {ad.mean() - fp.mean():+.4f} PPL (n={len(ad)}/{len(fp)})")

    missing = [r["run"] for r in rows if r["part"] == "2" and not r.get("finished")]
    if missing:
        md += ["", f"Not finished yet ({len(missing)}): " + ", ".join(missing)]
    open(R + "results/precision_report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
