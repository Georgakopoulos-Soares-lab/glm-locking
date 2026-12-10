"""Per-channel rescaling symmetries around the 32 locked-type matrices of Evo-1 and Evo-2 (AUDIT N.33, N.41).

For a locked-type matrix W (Hyena out_filter_dense, attention out_proj), input channel j of W is produced by
the layer before it, and that channel is multilinear in a few rows of earlier weights ("factors"). Multiplying
column j of W by s and one factor row (with every bias attached to that row) by 1/s leaves the function
unchanged. This module is the only place that knows where those rows live.

  Evo-2 (vortex; interleave on, column_split off, no projection / short-filter / QKV biases)
      Hyena channel j      <- projections rows 3j (x2), 3j+1 (x1), 3j+2 (v)
      attention channel j  <- Wqkv row 2H+j (V)
  Evo-1 (stripedhyena; column_split on, 32 heads of 128; projection, short-filter and QKV biases)
      Hyena channel j = head h, dim d  <- projections rows h*3D + d (x2), h*3D + D + d (x1), h*3D + 2D + d (v),
                                          each with projections.bias and filter.short_filter_bias at that index
      attention channel j  <- Wqkv row 2H+j (V), with Wqkv.bias at that index
The last factor of every pair is the v row, the one the hidden lock deflates.
"""
from dataclasses import dataclass
import torch


@dataclass
class Factor:
    rows: torch.Tensor          # rows[j] = the row (and bias index) feeding channel j
    weight: torch.Tensor
    biases: list                # 1-D tensors indexed like the weight's rows


@dataclass
class Pair:
    name: str
    W: torch.Tensor             # locked-type matrix; column j is channel j
    factors: list               # [x2, x1, v] (Hyena) or [V] (attention)


def pairs(model, family):
    assert family in ("evo1", "evo2"), family
    out = []
    for i, blk in enumerate(model.blocks):
        if hasattr(blk, "out_filter_dense"):
            W = blk.out_filter_dense.weight
            H, dev = W.shape[1], W.device
            j = torch.arange(H, device=dev)
            if family == "evo2":
                rows = [3 * j, 3 * j + 1, 3 * j + 2]
            else:
                D = blk.filter.hidden_size_per_attention_head
                base = (j // D) * 3 * D + j % D
                rows = [base, base + D, base + 2 * D]
            biases = [b for b in (getattr(blk.projections, "bias", None),
                                  getattr(blk.filter, "short_filter_bias", None)) if b is not None]
            out.append(Pair(f"blocks.{i}.out_filter_dense", W,
                            [Factor(r, blk.projections.weight, biases) for r in rows]))
        elif hasattr(blk, "inner_mha_cls"):
            mha = blk.inner_mha_cls
            W = mha.out_proj.weight
            H = W.shape[1]
            rows = 2 * H + torch.arange(H, device=W.device)
            biases = [b for b in (getattr(mha.Wqkv, "bias", None),) if b is not None]
            out.append(Pair(f"blocks.{i}.inner_mha_cls.out_proj", W, [Factor(rows, mha.Wqkv.weight, biases)]))
    return out


@torch.no_grad()
def scale_column(W, s):
    """Column j of W times s[j] (s: one entry per channel, in W's dtype)."""
    W.mul_(s[None, :])


@torch.no_grad()
def scale_factor(f, s):
    """Row f.rows[j] of the factor's weight, and the same index of each attached bias, times s[j]."""
    f.weight[f.rows] = f.weight[f.rows] * s[:, None].to(f.weight.dtype)
    for b in f.biases:
        b[f.rows] = b[f.rows] * s.to(b.dtype)


@torch.no_grad()
def log2_norms(p):
    """(n_factors + 1, H) float64: log2 of the column norms of W, then of each factor's rows."""
    rows = [p.W.double().norm(dim=0)] + [f.weight[f.rows].double().norm(dim=1) for f in p.factors]
    return torch.log2(torch.stack(rows))


@torch.no_grad()
def imbalance(p):
    """Per channel, the largest |log2| offset of a factor norm from the channel's balanced value."""
    L = log2_norms(p)
    return (L - L.mean(0, keepdim=True)).abs().max(0).values
