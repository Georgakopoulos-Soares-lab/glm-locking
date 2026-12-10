"""Locks for ESM3-open (AUDIT N.97). Pure torch; runs in the esm3 environment.

SpecDef on the 48 attention output projections (blocks[i].attn.out_proj), and the compensation-free lock on the
value-row / out_proj-column channel pairs of the same blocks. Both are built deterministically from the pretrained
weights, so the "released" model is a pure function of (pretrained weights, alpha, k).

SpecDefLinear has the forward semantics of scripts/lock_specdef.py::SpecDefLinear (output-side compensation):
autocast is disabled, h = W~ x and out = C h are computed in the wider of the stored dtypes (fp32, or f64 at L2),
and the result is cast back to the input dtype.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecDefLinear(nn.Module):
    def __init__(self, inflated: nn.Linear, comp: nn.Linear):
        super().__init__()
        self.linear = inflated      # W~
        self.comp = comp            # C, output side: C @ W~ = W

    def forward(self, x):
        with torch.autocast(device_type="cuda", enabled=False):
            w_dtype = self.linear.weight.dtype
            _x = x.double() if w_dtype == torch.float64 else x.float()
            h = self.linear(_x)
            c_w = self.comp.weight
            if c_w.dtype == torch.float64 or h.dtype == torch.float64:
                out = F.linear(h.double(), c_w.double(), None)
            else:
                out = F.linear(h, c_w.float(), None)
        return out.to(x.dtype)


def attn_blocks(model):
    return [b.attn for b in model.transformer.blocks]


def specdef_pair(W, alpha, k):
    """W (d_out x d_in), f64 SVD. Returns (W~, C) in f64 with C @ W~ = W."""
    Wd = W.double()
    U, S, Vh = torch.linalg.svd(Wd, full_matrices=False)
    St = S.clone(); St[:k] = St[:k] * alpha
    Wt = (U * St) @ Vh
    C = (U * (S / St)) @ U.T
    return Wt, C


def apply_specdef(model, alpha=1e5, k=25, dtype=torch.float32):
    """Replace every attn.out_proj by a SpecDefLinear pair. Returns per-layer reconstruction stats."""
    stats = []
    for i, a in enumerate(attn_blocks(model)):
        lin = a.out_proj
        assert lin.bias is None
        W = lin.weight.data
        Wt, C = specdef_pair(W, alpha, k)
        dev = W.device
        inf = nn.Linear(W.shape[1], W.shape[0], bias=False).to(dev)
        cmp = nn.Linear(W.shape[0], W.shape[0], bias=False).to(dev)
        inf.weight.data = Wt.to(dtype).to(dev).contiguous()
        cmp.weight.data = C.to(dtype).to(dev).contiguous()
        rec = (cmp.weight.double() @ inf.weight.double() - W.double()).abs().max().item()
        stats.append(dict(block=i, sigma_max=float(torch.linalg.matrix_norm(Wt, 2)), rec_err=rec,
                          w_absmax=float(W.abs().max())))
        a.out_proj = SpecDefLinear(inf, cmp)
    return stats


def fuse_specdef(model):
    """Informed attacker: replace each pair by one nn.Linear with weight (C @ W~) computed in f64, stored fp32."""
    n = 0
    for a in attn_blocks(model):
        if isinstance(a.out_proj, SpecDefLinear):
            p = a.out_proj
            Wf = (p.comp.weight.double() @ p.linear.weight.double()).float()
            lin = nn.Linear(Wf.shape[1], Wf.shape[0], bias=False).to(Wf.device)
            lin.weight.data = Wf.contiguous()
            a.out_proj = lin; n += 1
    return n


def _vo(a):
    """(qkv weight, value-row offset, out_proj weight) for one attention module."""
    qkv = a.layernorm_qkv[1]
    assert qkv.bias is None and isinstance(a.out_proj, nn.Linear) and a.out_proj.bias is None
    d = a.out_proj.weight.shape[1]
    return qkv.weight.data, 2 * d, a.out_proj.weight.data


@torch.no_grad()
def apply_compfree(model, E=32, n=25):
    """Divide the value rows of the n largest-norm out_proj input channels by 2^E, multiply the columns by 2^E."""
    s = 2.0 ** E
    chosen = []
    for a in attn_blocks(model):
        Wqkv, off, Wo = _vo(a)
        idx = torch.topk(Wo.norm(dim=0), n).indices.sort().values
        Wqkv[off + idx] /= s
        Wo[:, idx] *= s
        chosen.append(idx.tolist())
    return chosen


@torch.no_grad()
def canonicalise(model):
    """Balance every value-row / out_proj-column pair of every attention block (power-of-two scale).
    Each pair is disjoint from every other, so one pass is the fixed point. Uses only the architecture."""
    moved = 0
    for a in attn_blocks(model):
        Wqkv, off, Wo = _vo(a)
        d = Wo.shape[1]
        r = Wqkv[off:off + d].double().norm(dim=1)
        c = Wo.double().norm(dim=0)
        e = torch.floor(0.5 * torch.log2(c / r) + 0.5)        # round(log2 sqrt(c/r))
        sc = torch.pow(2.0, e)
        Wqkv[off:off + d] *= sc.to(Wqkv.dtype)[:, None]
        Wo /= sc.to(Wo.dtype)[None, :]
        moved += int((e != 0).sum())
    return moved


def freeze(model, what):
    """what: 'C' -> the 48 compensation matrices; 'pairs' -> the 48 SpecDef pairs (C and W~)."""
    n = 0
    for a in attn_blocks(model):
        p = a.out_proj
        assert isinstance(p, SpecDefLinear), "freeze needs the SpecDef structure"
        mods = [p.comp] if what == "C" else [p.comp, p.linear]
        for m in mods:
            for q in m.parameters():
                q.requires_grad_(False); n += q.numel()
    return n


def build_locked(model, lock, level="L1"):
    """lock: none | specdef | compfree. Returns a dict of release stats."""
    if lock == "specdef":
        st = apply_specdef(model, 1e5, 25, torch.float64 if level == "L2" else torch.float32)
        return dict(lock="specdef", alpha=1e5, k=25, level=level, n_pairs=len(st),
                    rec_err_max=max(s["rec_err"] for s in st), sigma_max_max=max(s["sigma_max"] for s in st))
    if lock == "compfree":
        ch = apply_compfree(model, 32, 25)
        return dict(lock="compfree", alpha="2^32", n_channels=25, n_blocks=len(ch))
    assert lock == "none"
    return dict(lock="none")
