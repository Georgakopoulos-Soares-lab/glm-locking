"""Pure-PyTorch stand-in for flash_attn.modules.mha.MHA.

No flash-attn wheel exists for aarch64 + torch 2.9 + cu128, and building it from
source is impractical here. StripedHyena only uses MHA in 3 of 32 blocks, so this
reproduces the pieces Evo-1-8k-base actually exercises:

  * packed Wqkv  [3*embed_dim, embed_dim], ordered (three, heads, head_dim)
  * GPT-NeoX-style (non-interleaved) rotary over the full head dimension
  * causal self-attention via F.scaled_dot_product_attention
  * out_proj, which is what SpecDef wraps

It deliberately mirrors the parameter names so the released state dicts load with
Missing=0 / Unexpected=0, including the rotary_emb.inv_freq buffer.

Import this and call install() BEFORE constructing StripedHyena.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

# Flash/mem-efficient SDPA kernels have no double-backward
# (aten::_scaled_dot_product_flash_attention_backward), which breaks
# Hessian-vector products. Set MHA_SHIM_MATH=1 to force the math backend, which
# is differentiable twice. Slower, so only enable it for HVP work.
_FORCE_MATH = os.environ.get("MHA_SHIM_MATH", "0") == "1"


class _Rotary(nn.Module):
    def __init__(self, dim, base=10000.0, device=None):
        super().__init__()
        self.dim = dim
        self.base = float(base)
        self.interleaved = False
        inv = 1.0 / (self.base ** (torch.arange(0, dim, 2, device=device).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=True)
        self._cached = 0
        self._cos = self._sin = None

    def _build(self, seqlen, device, dtype):
        if self._cos is not None and seqlen <= self._cached and self._cos.device == device:
            return
        # fp32 throughout: inv_freq ships as bf16 in the checkpoint, and using that
        # dtype for the outer product would quantise the positions.
        t = torch.arange(seqlen, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.float())
        self._cos, self._sin = freqs.cos(), freqs.sin()
        self._cached = seqlen

    def apply(self, x):
        # x: (b, s, h, d) -- rotate the full head dim, NeoX split-halves convention
        b, s, h, d = x.shape
        self._build(s, x.device, x.dtype)
        cos = self._cos[:s].view(1, s, 1, d // 2)
        sin = self._sin[:s].view(1, s, 1, d // 2)
        x = x.float()
        x1, x2 = x[..., : d // 2], x[..., d // 2:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class MHA(nn.Module):
    def __init__(self, embed_dim, num_heads, num_heads_kv=None, rotary_emb_dim=0,
                 qkv_proj_bias=True, rotary_emb_base=10000, causal=True,
                 layer_idx=None, out_proj_bias=True, use_flash_attn=False,
                 device=None, dtype=None, **kwargs):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_heads_kv = num_heads_kv or num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.layer_idx = layer_idx
        self.rotary_emb_dim = rotary_emb_dim
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_proj_bias,
                              device=device, dtype=dtype)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=out_proj_bias,
                                  device=device, dtype=dtype)
        if rotary_emb_dim > 0:
            assert rotary_emb_dim == self.head_dim, \
                f"shim supports full-head rotary only (got {rotary_emb_dim} vs {self.head_dim})"
            self.rotary_emb = _Rotary(rotary_emb_dim, rotary_emb_base, device=device)

    def forward(self, x, inference_params=None, **kwargs):
        b, s, _ = x.shape
        qkv = self.Wqkv(x).view(b, s, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if self.rotary_emb_dim > 0:
            q, k = self.rotary_emb.apply(q), self.rotary_emb.apply(k)
        # (b, s, h, d) -> (b, h, s, d)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float32
        if _FORCE_MATH:
            with sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v.to(dt),
                                                     is_causal=self.causal)
        else:
            out = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v.to(dt),
                                                 is_causal=self.causal)
        out = out.transpose(1, 2).reshape(b, s, self.embed_dim)
        return self.out_proj(out.to(self.out_proj.weight.dtype if hasattr(self.out_proj, 'weight')
                                    else out.dtype))


def install():
    """Patch the shim into stripedhyena.model in place of flash_attn's MHA."""
    import stripedhyena.model as M
    M.MHA = MHA
    return MHA
