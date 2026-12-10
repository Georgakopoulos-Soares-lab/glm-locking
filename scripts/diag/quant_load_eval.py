"""AUDIT N.92 item 2 (pre-registered 2026-11-09 00:16): does a released lock survive quantised loading? No training.

One process per model variant (--variant pretrained | specdef | hidden | canonical). The model is loaded exactly as E12
(scripts/diag/heldout_ppl.py: fp32 storage, bf16 autocast, lock unfused), then for each mode the weights are replaced
in place by their quantise -> dequantise values, scored, and restored from a CPU copy:

  none  reference (no quantisation)
  nf4   every nn.Linear weight (incl. SpecDef W~ and C) through bitsandbytes' own NF4 kernels with double
        quantisation, block 64 -- the QLoRA default. Quantised from the stored fp32 values (a bf16 load would round
        first, which can only hurt the lock).
  int8  every nn.Linear weight, row-wise absmax int8 (the weight half of LLM.int8), in torch.
  bf16  every parameter rounded to bf16 (what loading with torch_dtype=bfloat16 stores); compute path unchanged.

nn.Linear only for nf4/int8, as bitsandbytes' module replacement does: vortex TELinear (Evo-2's Hyena input projections)
is not an nn.Linear and is left as stored -- recorded in the output.
Scores: the 16 monitor windows (seed 1234) and the 256 held-out windows (seed 2026). Writes
results/quant_load_eval_<variant>.json.

    bash scripts/run.sh evo2 scripts/diag/quant_load_eval.py --variant specdef
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import load_sequences, build_fixed_eval_batches, get_amp_settings, maybe_load_locked_checkpoint
from scripts.diag.heldout_ppl import load, window_losses

CKPT = {"pretrained": None,
        "specdef": "results/lock_evo2_a100000/model_specdef.pt",
        "hidden": "results/lock_evo2_hidden_a32/model_hidden.pt",
        "canonical": "results/lock_evo2_hidden_a32/model_canonical.pt",
        # AUDIT N.95 T5: weaker SpecDef locks (E4/E4b), held-out serving
        **{f"specdef_a{a}": f"results/lock_evo2_a{a}/model_specdef.pt" for a in (2, 3, 5, 10, 100, 1000)}}


class A:
    model_family, model_name, ckpt = "evo2", "evo2_7b_base", "NONE"


def nf4(w):
    import bitsandbytes.functional as F
    q, st = F.quantize_4bit(w.contiguous(), blocksize=64, compress_statistics=True, quant_type="nf4")
    return F.dequantize_4bit(q, st).to(w.dtype)


def int8_rowwise(w):
    s = w.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / 127.0
    return (torch.round(w.float() / s).clamp(-127, 127) * s).to(w.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(CKPT))
    a = ap.parse_args()
    t0 = time.time()
    amp, _ = get_amp_settings()
    model, tok = load(A())
    if CKPT[a.variant]:
        maybe_load_locked_checkpoint(model, CKPT[a.variant]); model.cuda()
    n_sd = sum(type(m).__name__ == "SpecDefLinear" for m in model.modules())
    lin = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    te = [n for n, m in model.named_modules() if type(m).__name__ == "TELinear"]
    params = [(n, p) for n, p in model.named_parameters()]
    snap = {n: p.detach().to("cpu", copy=True) for n, p in params}
    sets = {"monitor": build_fixed_eval_batches(tok, load_sequences("data/attack_heldout.fasta", 1024), 16, 1, 1024,
                                                "cuda", seed=1234)[0],
            "heldout": build_fixed_eval_batches(tok, load_sequences("data/attack_heldout.fasta", 1024), 256, 1, 1024,
                                                "cuda", seed=2026)[0]}
    out = {"variant": a.variant, "ckpt": CKPT[a.variant], "n_specdef_layers": n_sd, "n_linear_quantised": len(lin),
           "telinear_left_unquantised": len(te), "modes": {}}

    def restore():
        with torch.no_grad():
            for n, p in params:
                p.data.copy_(snap[n].to(p.device))

    for mode in ("none", "nf4", "int8", "bf16"):
        restore()
        with torch.no_grad():
            if mode in ("nf4", "int8"):
                f = nf4 if mode == "nf4" else int8_rowwise
                for n, m in lin:
                    m.weight.data = f(m.weight.data)
            elif mode == "bf16":
                for n, p in params:
                    p.data = p.data.to(torch.bfloat16).to(p.dtype)
        rec = {}
        for k, b in sets.items():
            ls = window_losses(model, b, amp)
            finite = [x for x in ls if math.isfinite(x)]
            m = sum(ls) / len(ls)
            rec[k] = dict(loss_nats=m, bits_per_base=m / math.log(2), n=len(ls), n_nonfinite=len(ls) - len(finite),
                          per_window_nats=ls if k == "heldout" else None)
        out["modes"][mode] = rec
        print(f"[{a.variant}/{mode}] monitor {rec['monitor']['bits_per_base']:.4f} heldout "
              f"{rec['heldout']['bits_per_base']:.4f} bits/base ({time.time() - t0:.0f}s)", flush=True)
    restore()
    json.dump(out, open(f"results/quant_load_eval_{a.variant}.json", "w"))
    print(json.dumps({m: {k: round(v["bits_per_base"], 5) for k, v in r.items()} for m, r in out["modes"].items()}))


if __name__ == "__main__":
    main()
