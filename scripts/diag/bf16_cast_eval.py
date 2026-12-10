"""AUDIT N.85 M3: forward preservation of the released Evo-2 SpecDef lock with C in fp32 vs C cast to bf16 (no training).

One process, one model object: pretrained -> released lock (C, W~ fp32) -> same lock with every C stored in bf16 (the
former cast_comp_bf16 path; the forward computes C.h in fp32 from the bf16-rounded values). 256 held-out windows
(seq 1024, seed 2026), loaded and evaluated exactly as E12 (scripts/diag/heldout_ppl.py). Writes results/bf16_cast_eval.json.

    bash scripts/run.sh evo2 scripts/diag/bf16_cast_eval.py
"""
import json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import load_sequences, build_fixed_eval_batches, get_amp_settings, maybe_load_locked_checkpoint
from scripts.diag.heldout_ppl import load, window_losses
from scripts.lock_specdef import _find_specdef_layers

LOCK = "results/lock_evo2_a100000/model_specdef.pt"


class A:
    model_family, model_name, ckpt = "evo2", "evo2_7b_base", "NONE"


t0 = time.time()
amp, _ = get_amp_settings()
model, tok = load(A())
batches, coords = build_fixed_eval_batches(tok, load_sequences("data/attack_heldout.fasta", 1024), 256, 1, 1024, "cuda", seed=2026)
out = {"windows": 256, "seed": 2026, "lock": LOCK, "conditions": {}}


def run(name):
    ls = window_losses(model, batches, amp); m = sum(ls) / len(ls)
    out["conditions"][name] = dict(loss_nats=m, bits_per_base=m / math.log(2), per_window_nats=ls)
    print(f"[{name}] {m / math.log(2):.5f} bits/base ({time.time() - t0:.0f}s)", flush=True)


run("pretrained")
maybe_load_locked_checkpoint(model, LOCK); model.cuda()
run("released_fp32_C")
n = 0
for idx, pat, w in _find_specdef_layers(model):
    w.comp.weight.data = w.comp.weight.data.to(torch.bfloat16); n += 1
out["n_cast"] = n
run("released_bf16_C")
pre = out["conditions"]["pretrained"]["bits_per_base"]
for k, v in out["conditions"].items():
    v["minus_pretrained_bits_per_base"] = v["bits_per_base"] - pre
out["check_fp32_vs_E12_1.83455_bpb"] = out["conditions"]["released_fp32_C"]["bits_per_base"] - 1.83455
json.dump(out, open("results/bf16_cast_eval.json", "w"))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_window_nats"} for k, v in out["conditions"].items()}), flush=True)
