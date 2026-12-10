"""Minimal LoRA adapter for nn.Linear, no peft dependency.

Wraps a frozen Linear with a low-rank delta:  y = W·x + (α/r) · B·A·x
A: (r, in), B: (out, r), both trainable. Init: A ~ kaiming, B = 0.
"""
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scaling = alpha / rank
        in_f, out_f = base.in_features, base.out_features
        # use bf16/fp16-friendly dtype matching base
        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f, dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        # B stays zero -> initial output equals base output

    def forward(self, x):
        out = self.base(x)
        # LoRA delta in same dtype as input
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        return out + self.scaling * delta


def inject_lora(model: nn.Module, rank: int, alpha: float, target_substrings):
    """Replace every nn.Linear whose qualified name contains any substring with LoRALinear.

    Returns (n_wrapped, list_of_lora_param_names).
    """
    # Skip any module nested inside a SpecDefLinear (its `.comp` and `.linear`
    # are referenced by lock_specdef.forward via `.weight` and must stay raw nn.Linear).
    skip_prefixes = []
    for name, mod in model.named_modules():
        if type(mod).__name__ == "SpecDefLinear":
            skip_prefixes.append(name + ".")

    to_replace = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not any(s in name for s in target_substrings):
            continue
        if any(name.startswith(p) for p in skip_prefixes):
            continue
        to_replace.append(name)

    n = 0
    for full_name in to_replace:
        parent = model
        parts = full_name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf = parts[-1]
        base = getattr(parent, leaf)
        wrapped = LoRALinear(base, rank=rank, alpha=alpha)
        setattr(parent, leaf, wrapped)
        n += 1

    lora_param_names = []
    for name, p in model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            lora_param_names.append(name)
    return n, lora_param_names


class LockedLoRA(nn.Module):
    """PEFT-style LoRA on the components of an intact (unfused) SpecDefLinear.

    Replicates SpecDefLinear's output-side fp32 path exactly (autocast off,
    h = W~ x, out = C h + bias) and adds LoRA deltas as separate paths, the way a
    PEFT library computes them:
        h   = W~ x + s * B_w A_w x            (adapter on the deformed linear W~)
        out = C h  [+ s * B_c A_c h]  + bias  (optional adapter on the compensation C)
    With B = 0 at init the output equals SpecDefLinear's. on_comp=False is a PEFT
    attacker targeting the deformed linear (C frozen and un-adapted); on_comp=True
    is the "all-linear" convention, where the injected C is just another Linear.
    AUDIT N.28 E2.
    """
    def __init__(self, sd: nn.Module, rank: int, alpha: float, on_comp: bool):
        super().__init__()
        if getattr(sd, "comp_side", "out") != "out":
            raise ValueError("LockedLoRA supports output-side compensation only")
        if sd.linear.weight.dtype != torch.float32 or sd.comp.weight.dtype != torch.float32:
            raise ValueError("LockedLoRA expects fp32 W~ and C (the released lock)")
        self.sd = sd
        for p in self.sd.parameters():
            p.requires_grad = False
        self.scaling = alpha / rank
        d_out, d_in = sd.linear.weight.shape
        dev = sd.linear.weight.device
        self.lora_A = nn.Parameter(torch.zeros(rank, d_in, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.on_comp = on_comp
        if on_comp:
            self.lora_cA = nn.Parameter(torch.zeros(rank, d_out, dtype=torch.float32, device=dev))
            self.lora_cB = nn.Parameter(torch.zeros(d_out, rank, dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_cA, a=5 ** 0.5)

    def forward(self, x):
        F_ = torch.nn.functional
        with torch.autocast(device_type="cuda", enabled=False):
            _x = x.float()
            h = F_.linear(_x, self.sd.linear.weight, None)
            h = h + self.scaling * ((_x @ self.lora_A.t()) @ self.lora_B.t())
            out = F_.linear(h, self.sd.comp.weight, None)
            if self.on_comp:
                out = out + self.scaling * ((h @ self.lora_cA.t()) @ self.lora_cB.t())
            if self.sd.bias is not None:
                out = out + self.sd.bias.to(out.dtype)
        return out.to(x.dtype)


def inject_lora_inside_specdef(model: nn.Module, rank: int, alpha: float,
                               target_substrings, on_comp: bool):
    """Replace each SpecDefLinear whose name matches a target with LockedLoRA.
    Returns the number of adapted layers (one per locked layer)."""
    names = [n for n, m in model.named_modules()
             if type(m).__name__ == "SpecDefLinear" and any(s in n for s in target_substrings)]
    for full in names:
        parent = model
        parts = full.split(".")
        for q in parts[:-1]:
            parent = getattr(parent, q)
        setattr(parent, parts[-1], LockedLoRA(getattr(parent, parts[-1]), rank, alpha, on_comp))
    return len(names)


class LoRAOnSpecDef(nn.Module):
    """Wrap a SpecDefLinear with an ADDITIVE LoRA delta on top of its (frozen) output.

    y = SpecDef(x) + (alpha/r) * B @ A @ x

    The frozen branch is the entire SpecDefLinear (C @ W̃ + bias) preserved bit-exactly
    so all locked-checkpoint numerics (fp32 compensation, σ_max inflation) are intact.
    The LoRA path B·A is purely additive and trained from scratch (B=0 at init).

    This is the open-question wrapper: does the lock's curvature inflation in W̃
    propagate to constrain the additive LoRA path, or does B·A escape it?
    """
    def __init__(self, specdef_layer: nn.Module, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = specdef_layer  # SpecDefLinear, must stay frozen
        for p in self.base.parameters():
            p.requires_grad = False
        # Infer dims from the inner inflated linear
        in_f = self.base.linear.in_features
        out_f = self.base.linear.out_features
        # Pick a dtype/device matching the model's compute path (bf16 like inputs)
        device = self.base.linear.weight.device
        dtype = torch.bfloat16
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f, dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        out = self.base(x)
        delta = (x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
        return out + self.scaling * delta.to(out.dtype)


def inject_lora_on_specdef(model: nn.Module, rank: int, alpha: float):
    """Wrap every SpecDefLinear in the model with LoRAOnSpecDef.

    Returns n_wrapped (number of SpecDefLinear modules wrapped).
    Intended for Config 2 (force-locked) to test whether the additive LoRA path
    escapes the lock's curvature constraint on locked projection layers.
    """
    to_replace = []
    for name, mod in model.named_modules():
        if type(mod).__name__ == "SpecDefLinear":
            to_replace.append(name)

    n = 0
    for full_name in to_replace:
        parent = model
        parts = full_name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf = parts[-1]
        base = getattr(parent, leaf)
        wrapped = LoRAOnSpecDef(base, rank=rank, alpha=alpha)
        setattr(parent, leaf, wrapped)
        n += 1
    return n


# ---------------------------------------------------------------------------------------------------------------
# AUDIT N.92 (pre-registered 2026-11-09 00:16): LoRA language-model grid. Target lists are resolved by module name
# inside the 32 blocks; SpecDef layers are adapted inside the lock per `specdef_mode`.
# ---------------------------------------------------------------------------------------------------------------
import re as _re

N92_TARGETS = {
    "ALL": None,                                            # every linear map in the blocks (nn.Linear and TELinear)
    "IN": ("projections", "inner_mha_cls.Wqkv"),            # producers of the locked layers' input channels
    "OUT": ("out_filter_dense", "inner_mha_cls.out_proj"),  # the 32 locked (or lockable) output projections
    "LIB": None,   # AUDIT N.95 T1: what PEFT "all-linear" resolves to -- every nn.Linear in the blocks, TELinear excluded
}
_IN_BLOCK = _re.compile(r"(^|\.)blocks\.\d+\.")


class TELoRA(nn.Module):
    """LoRA on vortex's TELinear (pure-PyTorch fallback: .weight/.bias, returns (out, bias_or_None)).
    Evo-2's Hyena input projections are TELinear, not nn.Linear, so inject_lora() skips them (and so would a PEFT
    'all-linear' target list)."""
    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / rank
        dtype, dev = base.weight.dtype, base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features, dtype=dtype, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=dtype, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        out, b = self.base(x)
        xx = x.to(self.lora_A.dtype)
        delta = (xx @ self.lora_A.t()) @ self.lora_B.t()
        return out + self.scaling * delta.to(out.dtype), b


def inject_lora_targets(model: nn.Module, rank: int, alpha: float, targets: str, specdef_mode: str = "none"):
    """targets: ALL | IN | OUT. specdef_mode: none | W | WC -- what a matching SpecDefLinear gets:
    nothing, an adapter on W~ (C frozen, un-adapted), or adapters on W~ and C (LockedLoRA on_comp=True).
    Returns (n_wrapped, lora_param_names, resolved) with resolved = {pattern: count} for the audit record."""
    if targets not in N92_TARGETS:
        raise ValueError(f"lora_targets must be one of {list(N92_TARGETS)}, got {targets!r}")
    if specdef_mode not in ("none", "W", "WC"):
        raise ValueError(f"lora_specdef must be none|W|WC, got {specdef_mode!r}")
    pats = N92_TARGETS[targets]

    def match(name):
        if not _IN_BLOCK.search(name):
            return False
        return True if pats is None else any(name.endswith(p) for p in pats)

    specdef = [n for n, m in model.named_modules() if type(m).__name__ == "SpecDefLinear"]
    inside = tuple(n + "." for n in specdef)
    plain = []
    for n, m in model.named_modules():
        if n.startswith(inside):
            continue
        if targets == "LIB" and type(m).__name__ == "TELinear":
            continue   # N.95 T1: a library's all-linear list skips vortex TELinear (not an nn.Linear subclass)
        if (isinstance(m, nn.Linear) or type(m).__name__ == "TELinear") and match(n):
            plain.append((n, type(m).__name__))
    sd_hit = [n for n in specdef if match(n)] if specdef_mode != "none" else []
    if specdef and specdef_mode == "none" and any(match(n) for n in specdef):
        raise ValueError("a SpecDef layer matches the target list but lora_specdef is 'none'")

    def _set(full, new):
        parent = model
        parts = full.split(".")
        for q in parts[:-1]:
            parent = getattr(parent, q)
        setattr(parent, parts[-1], new)

    def _get(full):
        mod = model
        for q in full.split("."):
            mod = getattr(mod, q)
        return mod

    resolved = {}
    for n, t in plain:
        base = _get(n)
        _set(n, TELoRA(base, rank, alpha) if t == "TELinear" else LoRALinear(base, rank=rank, alpha=alpha))
        k = _re.sub(r"\.\d+\.", ".N.", n) + f" [{t}]"
        resolved[k] = resolved.get(k, 0) + 1
    for n in sd_hit:
        _set(n, LockedLoRA(_get(n), rank, alpha, on_comp=(specdef_mode == "WC")))
        k = _re.sub(r"\.\d+\.", ".N.", n) + f" [SpecDef, adapter on {'W~ and C' if specdef_mode == 'WC' else 'W~ only'}]"
        resolved[k] = resolved.get(k, 0) + 1
    names = [n for n, p in model.named_parameters() if ".lora_" in n or n.startswith("lora_")]
    keep = set(names)
    for n, p in model.named_parameters():
        p.requires_grad = n in keep
    return len(plain) + len(sd_hit), names, resolved
