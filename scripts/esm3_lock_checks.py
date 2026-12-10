"""AUDIT N.97 release checks for the ESM3-open locks (tensor level; no training, no held-out data).

1. SpecDef (alpha 1e5, k 25, 48 attn.out_proj): f64 reconstruction error max|C W~ - W|, sigma_max(W~), and the fused
   fp32 matrix's error against W.
2. Compensation-free (2^32, 25 channels per block): the per-channel products (value row x out_proj column) are equal
   to the original's bit for bit, in fp32 and after rounding every tensor to bf16; and the locked weights rounded to bf16
   equal the original rounded to bf16 then rescaled (power-of-two exactness).
3. Canonicalisation: canon(compfree(model)) == canon(model) for every tensor of the state dict (torch.equal).
Writes results/n97_esm3_lock_checks.json.

    bash scripts/run.sh esm3 scripts/esm3_lock_checks.py
"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esm3_pilot import build_model
from src.esm3_lock import (apply_specdef, fuse_specdef, apply_compfree, canonicalise, attn_blocks, _vo)

t0 = time.time(); out = {}
base = build_model(False)
W0 = [a.out_proj.weight.detach().clone() for a in attn_blocks(base)]
V0 = [_vo(a)[0][_vo(a)[1]:].detach().clone() for a in attn_blocks(base)]
out["pretrained_param_dtypes"] = sorted({str(p.dtype) for p in base.parameters()})
out["pretrained_values_bf16_exact"] = all(torch.equal(p.data, p.data.bfloat16().float()) for p in base.parameters())

# 1. SpecDef
st = apply_specdef(base, 1e5, 25, torch.float32)
out["specdef"] = dict(n_pairs=len(st), rec_err_f64_max=max(s["rec_err"] for s in st),
                      w_absmax_max=max(s["w_absmax"] for s in st),
                      sigma_max_Wt_max=max(s["sigma_max"] for s in st))
fuse_specdef(base)
out["specdef"]["fused_fp32_err_max"] = max(float((a.out_proj.weight - w).abs().max())
                                            for a, w in zip(attn_blocks(base), W0))
del base; torch.cuda.empty_cache()

# 2. compensation-free
m = build_model(False)
chosen = apply_compfree(m, 32, 25)
ok32, ok16, okw = True, True, True
for a, w0, v0, idx in zip(attn_blocks(m), W0, V0, chosen):
    Wqkv, off, Wo = _vo(a)
    V = Wqkv[off:]
    for j in idx:
        p_new = torch.outer(Wo[:, j], V[j]); p_old = torch.outer(w0[:, j], v0[j])
        ok32 &= torch.equal(p_new, p_old)
        ok16 &= torch.equal(torch.outer(Wo[:, j].bfloat16(), V[j].bfloat16()),
                            torch.outer(w0[:, j].bfloat16(), v0[j].bfloat16()))
    okw &= torch.equal(Wo.bfloat16().float() / torch.where(torch.isin(torch.arange(Wo.shape[1], device=Wo.device),
                       torch.tensor(idx, device=Wo.device)), 2.0 ** 32, 1.0)[None, :], w0.bfloat16().float())
out["compfree"] = dict(n_blocks=len(chosen), channels_per_block=25, products_bit_exact_fp32=bool(ok32),
                       products_bit_exact_bf16=bool(ok16), bf16_rounding_commutes=bool(okw),
                       max_abs_locked_weight=max(float(_vo(a)[2].abs().max()) for a in attn_blocks(m)),
                       min_abs_nonzero_value_row=min(float(_vo(a)[0][_vo(a)[1]:][idx].abs()[_vo(a)[0][_vo(a)[1]:][idx] != 0].min())
                                                     for a, idx in zip(attn_blocks(m), chosen)))

# 3. canonicalisation: locked vs original
moved_locked = canonicalise(m)
sd_l = {k: v.detach().clone() for k, v in m.state_dict().items()}
del m; torch.cuda.empty_cache()
o = build_model(False)
moved_orig = canonicalise(o)
sd_o = o.state_dict()
diff = [k for k in sd_o if not torch.equal(sd_o[k], sd_l[k])]
out["canon"] = dict(n_tensors=len(sd_o), n_tensors_differing=len(diff), differing=diff[:10],
                    channels_moved_locked=moved_locked, channels_moved_original=moved_orig,
                    bit_identical=len(diff) == 0)
out["secs"] = round(time.time() - t0)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/n97_esm3_lock_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
