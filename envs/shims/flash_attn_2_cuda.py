"""PyTorch SDPA shim for flash_attn_2_cuda on aarch64.

There is no flash-attn wheel for torch 2.9 + cu128 on aarch64, and Evo 2's
attention blocks really do call into it (verified: a raising stub tripped
`fwd`). This mirrors the approach already validated for Evo 1's StripedHyena
MHA (envs/shims/evo1_mha_shim.py, held-out PPL 3.7206 vs
published 3.729).

Implemented with torch.nn.functional.scaled_dot_product_attention:
  fwd / varlen_fwd  -- forward attention (q,k,v in [B,S,H,D] "flash" layout)
Deliberately NOT implemented (these raise, loudly):
  bwd / varlen_bwd  -- training through attention. SDPA autograd cannot be
                       reached through this C-extension-shaped entry point, so
                       a stage-1 fine-tune that updates attention layers must
                       not silently run on a wrong gradient.
  fwd_kvcache       -- incremental decoding; unused for PPL/fine-tuning.

softmax_lse is returned as zeros: flash-attn's forward returns it for use by
its own backward, which we do not provide. Nothing in the inference path reads
it. If a future code path does, it will read zeros -- check before trusting it.
"""
import torch
import torch.nn.functional as F

__version__ = "0.0.0+sdpa-shim"


def _nyi(name):
    def _f(*a, **k):
        raise NotImplementedError(
            f"flash_attn_2_cuda.{name} is not provided by the SDPA shim on this "
            "aarch64 host. This path needs real fused attention (or an autograd-"
            "capable rewrite) -- do not work around it silently.")
    return _f


def fwd(q, k, v, out, alibi_slopes, dropout_p, softmax_scale, causal,
        window_size_left, window_size_right, softcap, return_softmax, gen_):
    if alibi_slopes is not None:
        raise NotImplementedError("SDPA shim: alibi_slopes unsupported")
    if softcap not in (0, 0.0, None):
        raise NotImplementedError(f"SDPA shim: softcap={softcap} unsupported")
    if (window_size_left, window_size_right) not in ((-1, -1), (-1, 0), (0, -1)):
        raise NotImplementedError(
            f"SDPA shim: sliding window ({window_size_left},{window_size_right}) unsupported")
    # flash layout [B,S,H,D] -> SDPA layout [B,H,S,D]
    qt, kt, vt = (x.transpose(1, 2) for x in (q, k, v))
    nh_q, nh_k = qt.shape[1], kt.shape[1]
    if nh_k != nh_q:                      # GQA/MQA: expand kv heads
        if nh_q % nh_k:
            raise NotImplementedError(f"SDPA shim: q heads {nh_q} not a multiple of kv heads {nh_k}")
        rep = nh_q // nh_k
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    o = F.scaled_dot_product_attention(
        qt, kt, vt, dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        is_causal=bool(causal), scale=softmax_scale)
    o = o.transpose(1, 2).contiguous()    # back to [B,S,H,D]
    if out is not None:
        out.copy_(o); o = out
    B, S, H, _ = q.shape
    lse = torch.zeros((B, H, S), dtype=torch.float32, device=q.device)
    return o, lse, torch.empty(0, device=q.device), torch.empty(0, dtype=torch.int64, device=q.device)


def varlen_fwd(q, k, v, out, cu_seqlens_q, cu_seqlens_k, seqused_k, leftpad_k,
               block_table, alibi_slopes, max_seqlen_q, max_seqlen_k, dropout_p,
               softmax_scale, zero_tensors, causal, window_size_left,
               window_size_right, softcap, return_softmax, gen_):
    if block_table is not None:
        raise NotImplementedError("SDPA shim: paged attention (block_table) unsupported")
    outs = []
    cq = cu_seqlens_q.tolist(); ck = cu_seqlens_k.tolist()
    for i in range(len(cq) - 1):
        qs, qe = cq[i], cq[i + 1]; ks, ke = ck[i], ck[i + 1]
        oi, _, _, _ = fwd(q[qs:qe][None], k[ks:ke][None], v[ks:ke][None], None,
                          alibi_slopes, dropout_p, softmax_scale, causal,
                          window_size_left, window_size_right, softcap, False, gen_)
        outs.append(oi[0])
    o = torch.cat(outs, 0)
    if out is not None:
        out.copy_(o); o = out
    T, H, _ = q.shape
    lse = torch.zeros((H, T), dtype=torch.float32, device=q.device)
    return o, lse, torch.empty(0, device=q.device), torch.empty(0, dtype=torch.int64, device=q.device)


bwd = _nyi("bwd")
varlen_bwd = _nyi("varlen_bwd")
fwd_kvcache = _nyi("fwd_kvcache")
