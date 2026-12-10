"""Large fixed-window held-out PPL of one checkpoint (AUDIT N.31 E12).

Loads the model as the fine-tune ran it: the bf16 network is upcast to fp32 storage BEFORE the
checkpoint is loaded (so fp32 updates are kept exactly), the lock stays unfused (SpecDefLinear, pair
in its stored dtype), and every forward runs under bf16 autocast, as evaluate_fixed() does.

Sets (seq 1024, batch 1, sequences >= 1024 bp; per-window losses are saved for paired comparisons):
  monitor     attack_heldout, the fine-tune's monitor windows (seed 1234; 16, or the run's own count), gate only
  heldout     attack_heldout, 256 windows, seed 2026
  genusclean  attack_heldout_genusclean, 128 windows, seed 2026
  retain      retain_general, 128 windows, seed 2026

Gate (only with --run_dir): the monitor coords must equal the run's eval_windows.json, and the
monitor loss must reproduce the run's logged val_loss within 0.002 nats (best: the minimum
monitor val_loss in metrics.csv; last: the last row).

    bash scripts/run.sh evo2 scripts/diag/heldout_ppl.py --ckpt results/X_locked/model_best.pt \
        --run_dir results/X_locked --which best --tag X_BEST
"""
import argparse, csv, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import (load_sequences, build_fixed_eval_batches, causal_lm_loss, get_amp_settings,
                       maybe_load_locked_checkpoint, load_evo_model)

SETS = [("monitor", "data/attack_heldout.fasta", 16, 1234),
        ("heldout", "data/attack_heldout.fasta", 256, 2026),
        ("genusclean", "data/attack_heldout_genusclean.fasta", 128, 2026),
        ("retain", "data/retain_general.fasta", 128, 2026)]
GATE_NATS = 0.002
# AUDIT N.96: sets run only when named in --sets (the default, empty --sets, runs SETS above unchanged).
EXTRA_SETS = [("phage_heldout", "data/phage_heldout.fasta", 256, 2026)]


def load(a):
    if a.model_family == "evo1":
        model, tok = load_evo_model(a.model_name or "evo-1-8k-base", "cuda")
    else:
        from src.model_adapters import load_model
        model, tok, _ = load_model(a.model_family, a.model_name, "cuda")
    for p in model.parameters():          # network_fp32 first, so the checkpoint's fp32 values survive
        if p.dtype in (torch.bfloat16, torch.float16):
            p.data = p.data.float()
    if getattr(a, "lora_cfg", ""):
        # AUDIT N.92: an adapter-only LoRA checkpoint. Rebuild the run's model (its lock, if any, then the same
        # LoRA injection), then load the adapters; every adapter tensor must be matched exactly.
        import yaml
        from src.lora import inject_lora_targets
        lc = yaml.safe_load(open(a.lora_cfg))
        if lc.get("locked_ckpt"):
            maybe_load_locked_checkpoint(model, lc["locked_ckpt"])
        _, names, resolved = inject_lora_targets(model, int(lc.get("lora_rank", 16)), float(lc.get("lora_alpha", 32.0)),
                                                 lc["lora_targets"], lc.get("lora_specdef", "none"))
        print("[lora_cfg] " + "; ".join(f"{v} x {k}" for k, v in sorted(resolved.items())), flush=True)
        if a.ckpt != "NONE":
            sd = torch.load(a.ckpt, map_location="cuda")
            miss, extra = sorted(set(names) - set(sd)), sorted(set(sd) - set(names))
            if miss or extra:
                raise RuntimeError(f"adapter checkpoint mismatch: missing {miss[:3]} ({len(miss)}), "
                                   f"unexpected {extra[:3]} ({len(extra)})")
            model.load_state_dict(sd, strict=False)
        return model, tok
    if a.ckpt != "NONE":
        maybe_load_locked_checkpoint(model, a.ckpt)
    return model, tok


@torch.no_grad()
def window_losses(model, batches, amp_dtype):
    model.eval()
    out = []
    for b in batches:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            o = model(b)
            logits = o[0] if isinstance(o, (tuple, list)) else o
            out.append(causal_lm_loss(logits, b).item())
    return out


def expected_loss(run_dir, which):
    rows = [r for r in csv.DictReader(open(os.path.join(run_dir, "metrics.csv")))
            if r.get("val_loss") not in (None, "") and r.get("eval_set", "monitor") == "monitor"]
    if which == "best":
        r = min(rows, key=lambda r: float(r["val_loss"]))
    else:
        r = rows[-1]
    return float(r["val_loss"]), int(r["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", default="evo2", choices=["evo1", "evo2"])
    ap.add_argument("--model_name", default="evo2_7b_base")
    ap.add_argument("--ckpt", default="NONE")
    ap.add_argument("--run_dir", default="")
    ap.add_argument("--which", default="ref", choices=["best", "last", "ref"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/e12_heldout.jsonl")
    ap.add_argument("--perwin_dir", default="results/e12_perwin")
    ap.add_argument("--lora_cfg", default="", help="AUDIT N.92: the run's YAML; --ckpt is then adapter-only")
    ap.add_argument("--sets", default="", help="AUDIT N.96: comma-separated set names from SETS + EXTRA_SETS; "
                    "default (empty) = the four E12 sets. Use a separate --out/--perwin_dir for extra sets.")
    a = ap.parse_args()
    t0 = time.time()
    amp_dtype, _ = get_amp_settings()
    model, tok = load(a)
    n_sd = sum(type(m).__name__ == "SpecDefLinear" for m in model.modules())
    rec = dict(tag=a.tag, family=a.model_family, ckpt=a.ckpt, which=a.which, n_specdef_layers=n_sd)
    perwin = {}
    ew = None
    if a.run_dir:   # AUDIT N.62: the monitor set has the run's own size (16 for every L run; 64 for the m32 runs)
        ew = json.load(open(os.path.join(a.run_dir, "eval_windows.json")))["sets"]["monitor"]["coords"]
    sets = SETS
    if a.sets:
        want = a.sets.split(",")
        sets = [x for x in SETS + EXTRA_SETS if x[0] in want]
        if len(sets) != len(want):
            raise SystemExit(f"unknown set in --sets {a.sets}")
    for name, path, n, seed in sets:
        if name == "monitor" and ew is not None:
            n = len(ew)
        seqs = load_sequences(path, 1024)
        batches, coords = build_fixed_eval_batches(tok, seqs, n, 1, 1024, "cuda", seed=seed)
        ls = window_losses(model, batches, amp_dtype)
        m = sum(ls) / len(ls)
        rec[name] = dict(n=len(ls), loss=m, bits_per_base=m / math.log(2), ppl=math.exp(m))
        perwin[name] = dict(seed=seed, coords=coords, loss=ls)
        if name == "monitor" and a.run_dir:
            exp, step = expected_loss(a.run_dir, a.which)
            same = [list(map(list, c)) for c in coords] == ew
            rec["gate"] = dict(coords_match=same, logged_loss=exp, logged_step=step, diff=m - exp,
                               passed=bool(same and abs(m - exp) <= GATE_NATS))
        print(f"[{a.tag}] {name:<10} n={len(ls):<4} loss={m:.5f} bpb={m / math.log(2):.5f} "
              f"ppl={math.exp(m):.4f}", flush=True)
    rec["secs"] = round(time.time() - t0)
    if "gate" in rec:
        print(f"[{a.tag}] GATE {'PASS' if rec['gate']['passed'] else 'FAIL'} {rec['gate']}", flush=True)
    os.makedirs(a.perwin_dir, exist_ok=True)
    with open(os.path.join(a.perwin_dir, f"{a.tag}.json"), "w") as f:
        json.dump(perwin, f)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
