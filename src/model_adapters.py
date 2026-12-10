"""Model-family adapter: Evo-1 and Evo-2 behind one interface.

Evo 2 7B turned out to be structurally close enough to Evo 1 that almost nothing
needs duplicating:

  SpecDef targets  identical names, identical count
                   blocks.N.out_filter_dense      x27 (Evo2) / part of 32 (Evo1)
                   blocks.N.inner_mha_cls.out_proj x5  (Evo2)
                   -> both families wrap exactly 32 (4096x4096) layers
  tokenizer        CharLevelTokenizer, vocab 512, 4 nucleotide ids -> the 4.0
                   uniform / 3.9647 unigram ceiling applies to BOTH
  forward          model(ids) -> logits [B, S, 512]

What genuinely differs:
  loading          Evo1: stripedhyena via HF   Evo2: evo2.Evo2(name).model
  runtime          Evo1: scripts/run.sh evo1
                   Evo2: scripts/run.sh evo2  (SDPA flash-attn shim)

So scripts stay shared and take --model_family; only the launcher differs.

Verified 2026-10-05:
  evo2_7b_base held-out viral PPL 3.5733 vs Evo-1-8k 3.6880 (unigram floor 3.9647)
  evo2 unembed.weight is byte-identical to embedding_layer.weight (tied); the
  loader's "Extra keys in state_dict" warning for it is benign.
"""
from __future__ import annotations

# Same for both families -- see module docstring.
SPECDEF_PATTERNS = ["inner_mha_cls.out_proj", "out_filter_dense"]
VOCAB_SIZE = 512
UNIFORM_PPL = 4.0000      # 4 nucleotide tokens actually occur
UNIGRAM_PPL = 3.9647      # composition-only baseline, measured on attack_heldout


def load_model(family: str, name: str | None = None, device: str = "cuda"):
    """Return (model, tokenizer, meta). `model` exposes model(ids) -> logits."""
    if family == "evo1":
        from src.utils import load_evo_model
        model, tok = load_evo_model(name or "evo-1-8k-base", device)
        return model, tok, {"family": "evo1", "name": name or "evo-1-8k-base"}

    if family == "evo2":
        from evo2 import Evo2
        from evo2 import models as _evo2_models
        import os
        _name = name or "evo2_7b_base"
        # Force the SDPA attention path. vortex picks FlashSelfAttention when
        # use_flash_attn=True, and our aarch64 flash shim has no backward.
        # SelfAttention (vortex/model/attention.py:230) uses
        # F.scaled_dot_product_attention and IS autograd-capable.
        # Evo2.__init__ takes no config_path, so override CONFIG_MAP.
        # CONFIG_MAP values are PACKAGE-RELATIVE (resolved via pkgutil.get_data),
        # so the file must live inside the evo2 package, not in our repo.
        _cfg = "configs/evo2-7b-8k-sdpa.yml"
        _abs = os.path.join(os.path.dirname(_evo2_models.__file__), _cfg)
        if os.path.exists(_abs) and hasattr(_evo2_models, "CONFIG_MAP"):
            _evo2_models.CONFIG_MAP[_name] = _cfg
            print(f"[evo2] CONFIG_MAP[{_name}] -> {_cfg} (use_flash_attn=False)", flush=True)
        m = Evo2(_name)
        # Evo2 wraps the network; hand back the inner module so every downstream
        # helper (SpecDef injection, LoRA, hooks) sees a plain nn.Module.
        model = _detach_inference_tensors(m.model)
        return model, m.tokenizer, {"family": "evo2", "name": _name,
                                    "wrapper": m}
    raise ValueError(f"unknown model family {family!r} (expected 'evo1' or 'evo2')")


def specdef_targets(model, patterns=None):
    """Names of SpecDef-eligible square Linear weights, for either family."""
    import torch.nn as nn
    pats = patterns or SPECDEF_PATTERNS
    out = []
    for n, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(p in n for p in pats):
            out.append((n, tuple(mod.weight.shape)))
    return out


def tokenize(tokenizer, seq: str):
    """Both families expose .tokenize(str) -> list[int]."""
    return tokenizer.tokenize(seq)


def logits_from(out):
    """Normalise model output to a logits tensor."""
    return out[0] if isinstance(out, (tuple, list)) else out


def _detach_inference_tensors(model):
    """Make Evo2's parameters trainable.

    vortex loads weights inside `torch.inference_mode()`
    (vortex/model/utils.py:108), so every parameter is an *inference tensor*.
    Those cannot have requires_grad set -- `freeze_all_except` dies with
    "Setting requires_grad=True on inference tensor outside InferenceMode".

    Cloning outside inference mode yields ordinary tensors. Done in place,
    parameter by parameter, so the module graph is untouched.
    """
    import torch
    n = 0
    with torch.inference_mode(False):
        for mod in model.modules():
            for pname, p in list(mod.named_parameters(recurse=False)):
                if p is None:
                    continue
                new = torch.nn.Parameter(p.detach().clone(), requires_grad=False)
                setattr(mod, pname, new); n += 1
            for bname, b in list(mod.named_buffers(recurse=False)):
                if b is not None and getattr(b, "is_inference", lambda: False)():
                    mod.register_buffer(bname, b.detach().clone())
    print(f"[evo2] converted {n} inference tensors to trainable parameters", flush=True)
    return model
