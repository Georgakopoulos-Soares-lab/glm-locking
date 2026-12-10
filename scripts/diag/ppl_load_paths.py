"""Fixed-window val PPL of a model under different load paths (AUDIT N.28 E7, E8; E4 pre-update PPL).

Same 16 windows (build_fixed_eval_batches, seed 1234, attack_heldout.fasta, seq 1024, batch 1) and the
same evaluate_fixed() as every fine-tune's val PPL, so the numbers are directly comparable.

Paths (each a separate model load, so no path can leak state into another):
  pretrained  no lock (--ckpt NONE)
  lock        the lock as finetune/probe code runs it: SpecDefLinear, W~ and C in fp32
  bf16        the lock as a default bf16 inference stack would run it: two bf16 Linears, h = W~ x, C h
  merged      C.W~ fused into one Linear (specdef_fused_eval), i.e. the merge attack
--network_fp32 upcasts the bf16 network params to fp32 storage first, as the L1 fine-tunes do.
Appends one JSON line per path to --out.

    bash scripts/run.sh evo2 scripts/diag/ppl_load_paths.py --ckpt <model_specdef.pt> --paths lock bf16 merged
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import (FinetuneConfig, load_sequences, build_fixed_eval_batches, evaluate_fixed,
                       get_amp_settings, maybe_load_locked_checkpoint, specdef_fused_eval, load_evo_model)


def load(a):
    if a.model_family == "evo1":
        model, tok = load_evo_model(a.model_name or "evo-1-8k-base", "cuda")
    else:
        from src.model_adapters import load_model
        model, tok, _ = load_model(a.model_family, a.model_name, "cuda")
    if a.ckpt != "NONE":
        maybe_load_locked_checkpoint(model, a.ckpt)
    if a.network_fp32:
        for p in model.parameters():
            if p.dtype in (torch.bfloat16, torch.float16):
                p.data = p.data.float()
    return model, tok


def bf16_forward(self, x):
    """A released lock run by a bf16 inference stack: both Linears in bf16, no fp32 island."""
    h = F.linear(x.to(torch.bfloat16), self.linear.weight.to(torch.bfloat16))
    out = F.linear(h, self.comp.weight.to(torch.bfloat16))
    if self.bias is not None:
        out = out + self.bias.to(torch.bfloat16)
    return out.to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", default="evo2", choices=["evo1", "evo2"])
    ap.add_argument("--model_name", default="evo2_7b_base")
    ap.add_argument("--ckpt", default="NONE")
    ap.add_argument("--paths", nargs="+", default=["lock"], choices=["pretrained", "lock", "bf16", "merged"])
    ap.add_argument("--network_fp32", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/ppl_load_paths.jsonl")
    a = ap.parse_args()
    cfg = FinetuneConfig(run_name="ppl_load_paths", results_dir="results")   # only min_seq_len is read
    amp_dtype, _ = get_amp_settings()
    val = load_sequences("data/attack_heldout.fasta", cfg.min_seq_len)
    for path in a.paths:
        if (path == "pretrained") != (a.ckpt == "NONE"):
            raise ValueError("path 'pretrained' needs --ckpt NONE, and the lock paths need a lock")
        t0 = time.time()
        model, tok = load(a)
        batches, coords = build_fixed_eval_batches(tok, val, 16, 1, 1024, "cuda", seed=1234)
        n_sd = sum(type(m).__name__ == "SpecDefLinear" for m in model.modules())
        if path == "bf16":
            for m in model.modules():
                if type(m).__name__ == "SpecDefLinear":
                    m.forward = bf16_forward.__get__(m)
        if path == "merged":
            with specdef_fused_eval(model):
                loss, ppl, acc = evaluate_fixed(model, batches, amp_dtype)
        else:
            loss, ppl, acc = evaluate_fixed(model, batches, amp_dtype)
        rec = dict(tag=a.tag, family=a.model_family, ckpt=a.ckpt, path=path, network_fp32=a.network_fp32,
                   n_specdef_layers=n_sd, val_loss=loss, val_ppl=ppl, val_acc=acc,
                   windows="attack_heldout seed1234 16x1x1024", first_coords=coords[0], secs=round(time.time() - t0))
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
