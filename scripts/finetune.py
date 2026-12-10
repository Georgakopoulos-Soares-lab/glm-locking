"""Fine-tune (attack) Evo blocks — runs with locked or unlocked initialization.

This is the "attacker" step: tries to repurpose the model for a new task.
Compare locked vs unlocked checkpoints to measure lock effectiveness.

Usage:
    # Via YAML config (preferred):
    python scripts/finetune.py --config configs/ft_v10.yaml               # mode from YAML
    python scripts/finetune.py --config configs/ft_v10.yaml --locked      # override: locked only
    python scripts/finetune.py --config configs/ft_v10.yaml --unlocked    # override: unlocked only

    # Via hardcoded defaults:
    python scripts/finetune.py --locked
    python scripts/finetune.py --unlocked
"""

import math
import os
import sys
import time
import argparse
from contextlib import nullcontext

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.utils import (
    FinetuneConfig,
    set_seed,
    get_amp_settings,
    setup_ddp,
    cleanup_ddp,
    wrap_ddp,
    load_sequences,
    split_sequences,
    build_batch,
    causal_lm_loss,
    next_token_accuracy,
    evaluate,
    specdef_fused_eval,
    build_fixed_eval_batches,
    evaluate_fixed,
    get_block_params,
    get_lock_targets,
    freeze_all_except,
    load_evo_model,
    maybe_load_locked_checkpoint,
    maybe_enable_gradient_checkpointing,
    inject_bypass_layers,
    inject_theorem8_layers,
    build_optimizer,
    save_history_csv,
    count_params,
    count_trainable,
    count_params_by_name,
    compute_svd_stats,
)

# ===========================================================================
# Shared hyperparameters (identical for locked and unlocked — fair comparison)
# ===========================================================================
_SHARED = dict(
    data_path="data/attack.fasta",
    val_data_path=None,  # if set, use as val (held-out); train_fraction then ignored for val split
    model_name="evo-1-8k-base",
    device="cuda:0",
    seed=42,
    train_fraction=0.9,
    min_seq_len=1024,

    train_steps=5000,
    lr=1e-5,
    batch_size=1,
    seq_len=1024,
    grad_accum_steps=4,
    val_every=100,
    eval_batches=16,
    max_grad_norm=1.0,
    optimizer_name="adamw",

    # Attack ALL 32 blocks (must match what was locked)
    target_blocks=set(range(32)),

    save_checkpoint=True,
    use_gradient_checkpointing=True,
)

LOCKED_CONFIG = FinetuneConfig(
    run_name="ft_attack_locked_v10",
    results_dir="results/ft_attack_locked_v10",
    locked_ckpt="results/lock_v10/model_locked.pt",
    **_SHARED,
)

UNLOCKED_CONFIG = FinetuneConfig(
    run_name="ft_attack_unlocked_v10",
    results_dir="results/ft_attack_unlocked_v10",
    locked_ckpt=None,
    **_SHARED,
)


# ===========================================================================
# YAML config loader
# ===========================================================================
class _MultiOptimizer:
    """Duck-typed optimiser holding several real optimisers.

    Needed only for locked_weights_f64, where the float64 locked layers use torch
    AdamW and the rest keep the 8-bit optimiser. Deliberately NOT a torch
    Optimizer subclass: it only has to satisfy the call sites in this training
    loop (step / zero_grad / param_groups). A GradScaler is still rejected below
    (it requires a real Optimizer); LR schedules are handled by _ManualLambdaLR.
    """

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    def step(self, *a, **k):
        for o in self.optimizers:
            o.step(*a, **k)

    def zero_grad(self, *a, **k):
        for o in self.optimizers:
            o.zero_grad(*a, **k)

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, sd):
        for o, s in zip(self.optimizers, sd["optimizers"]):
            o.load_state_dict(s)


class _ManualLambdaLR:
    """LambdaLR equivalent that works over _MultiOptimizer.

    torch's LRScheduler requires a real Optimizer, so the float64 Theorem 8 path
    (torch AdamW for f64 factors + 8-bit for the rest) previously could not run
    any warmup or cosine schedule at all. Mirrors LambdaLR semantics: the
    multiplier is applied at construction with step 0, then advanced by step().
    Per-param-group base lrs are preserved, so any factor/non-factor lr ratio is
    held fixed across warmup. (Until the AUDIT N.13 fix below, the float64 path
    itself rebuilt every group at cfg.lr, so the real ratio was 1:1, not 70:1.)
    """

    def __init__(self, optimizer, lr_lambda):
        self.optimizer = optimizer
        self.lr_lambda = lr_lambda
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._step_count = 0
        self._apply()

    def _apply(self):
        mult = self.lr_lambda(self._step_count)
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = base * mult

    def step(self):
        self._step_count += 1
        self._apply()

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self):
        return {"_step_count": self._step_count, "base_lrs": self.base_lrs}

    def load_state_dict(self, sd):
        self._step_count = sd["_step_count"]
        self.base_lrs = sd["base_lrs"]
        self._apply()


class _OffloadAdamW(torch.optim.Optimizer):
    """AdamW whose moment buffers live in pinned host memory.

    On GH200 the Grace LPDDR5X (~480 GB) sits behind NVLink-C2C, so exp_avg and
    exp_avg_sq can be kept there and streamed to the GPU one tensor at a time.
    Needed for Theorem 8 with k>=3 float64 factors: their moments (16 B/param)
    do not fit beside the model on a 96 GB GPU (k=3 OOMed at 94.9 GB).
    The update is torch 2.9's _single_tensor_adam with decoupled weight decay
    (non-amsgrad, non-capturable), op for op, so it matches
    torch.optim.AdamW(foreach=False); only where the state is stored changes.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0, dtype=torch.float32)
                    st["exp_avg"] = torch.zeros(p.shape, dtype=p.dtype, device="cpu").pin_memory()
                    st["exp_avg_sq"] = torch.zeros(p.shape, dtype=p.dtype, device="cpu").pin_memory()
                st["step"] += 1
                exp_avg = st["exp_avg"].to(p.device, non_blocking=True)
                exp_avg_sq = st["exp_avg_sq"].to(p.device, non_blocking=True)
                grad = p.grad
                if wd != 0:
                    p.mul_(1 - lr * wd)
                exp_avg.lerp_(grad, 1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                step = st["step"].item()
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                step_size = lr / bias_correction1
                bias_correction2_sqrt = bias_correction2 ** 0.5
                denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
                p.addcdiv_(exp_avg, denom, value=-step_size)
                # Stream-ordered D2H; the next step's H2D of the same buffer is
                # queued after it, so no explicit sync is needed for correctness.
                st["exp_avg"].copy_(exp_avg, non_blocking=True)
                st["exp_avg_sq"].copy_(exp_avg_sq, non_blocking=True)
        return loss


def _load_config(path: str, mode: str | None = None) -> list[FinetuneConfig]:
    """Load FinetuneConfig(s) from a YAML file.

    YAML must have a 'mode' field: 'locked', 'unlocked', or 'both'.
    The `mode` argument overrides the YAML field if provided.

    For mode='both', two configs are returned (locked first, unlocked second).
    The locked variant gets run_name + '_locked', the unlocked gets '_unlocked'.
    locked_ckpt is required in the YAML when mode includes locked.
    When mode includes unlocked, locked_ckpt is set to None for that config.
    """
    import yaml
    with open(path) as f:
        d = yaml.safe_load(f)

    yaml_mode = d.pop("mode", "both")
    effective_mode = mode or yaml_mode

    # Auto-derive results_dir from run_name
    base_run_name = d["run_name"]

    if "target_blocks" in d:
        val = d["target_blocks"]
        d["target_blocks"] = set(range(val)) if isinstance(val, int) else set(val)
    # YAML loads scientific notation as string (e.g. '5e-5') — cast to float
    for float_key in ("lr", "weight_decay", "warmup_fraction", "theorem8_factor_lr"):
        if float_key in d:
            d[float_key] = float(d[float_key])

    locked_ckpt = d.pop("locked_ckpt", None)

    # Drop keys not in the dataclass
    from dataclasses import fields as _fields
    valid = {f.name for f in _fields(FinetuneConfig)}
    dropped = sorted(k for k in d if k not in valid)
    if dropped:   # a misspelt key must not silently change a run
        print(f"[config] keys not in FinetuneConfig, ignored: {dropped}", flush=True)
    d = {k: v for k, v in d.items() if k in valid}

    configs = []
    if effective_mode in ("locked", "both"):
        if not locked_ckpt:
            raise ValueError(f"mode={effective_mode} requires 'locked_ckpt' in YAML")
        ld = {**d,
              "run_name": f"{base_run_name}_locked",
              "results_dir": f"results/{base_run_name}_locked",
              "locked_ckpt": locked_ckpt}
        configs.append(FinetuneConfig(**ld))
    if effective_mode in ("unlocked", "both"):
        ud = {**d,
              "run_name": f"{base_run_name}_unlocked",
              "results_dir": f"results/{base_run_name}_unlocked",
              "locked_ckpt": None}
        configs.append(FinetuneConfig(**ud))

    if not configs:
        raise ValueError(f"Invalid mode: {effective_mode}. Use 'locked', 'unlocked', or 'both'.")
    return configs


def main():
    parser = argparse.ArgumentParser(description="Fine-tune (attack) Evo")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--locked", action="store_true", help="Attack locked checkpoint")
    group.add_argument("--unlocked", action="store_true", help="Attack pretrained (unlocked) baseline")
    args, _ = parser.parse_known_args()

    # --- DDP setup (once for the whole process) ---
    rank, local_rank, world_size = setup_ddp()
    is_main = (rank == 0)

    if args.config:
        mode = "locked" if args.locked else ("unlocked" if args.unlocked else None)
        configs = _load_config(args.config, mode=mode)
    else:
        if not (args.locked or args.unlocked):
            parser.error("Either --config or --locked/--unlocked is required")
        configs = [LOCKED_CONFIG if args.locked else UNLOCKED_CONFIG]

    for i, cfg in enumerate(configs):
        if len(configs) > 1 and is_main:
            print(f"\n{'='*60}")
            print(f" STAGE {i+1}/{len(configs)}: {cfg.run_name}")
            print(f" locked_ckpt={'yes' if cfg.locked_ckpt else 'no'}")
            print(f"{'='*60}\n")
        _run_finetune(cfg, rank, local_rank, world_size)

    cleanup_ddp()


def _assert_optimizer_inputs(raw_model, is_main=True):
    """Fail loudly if nothing is trainable when the optimizer is built.

    freeze_all_except can report a correct trainable count while the optimizer
    still receives nothing (empty param group, wrong name filter). That produced
    a silent dead experiment once already.
    """
    tensors = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
    n_el = sum(p.numel() for _, p in tensors)
    if is_main:
        print(f"[guard] optimizer inputs: {len(tensors)} tensors, {n_el:,} parameters",
              flush=True)
    if not tensors or n_el == 0:
        raise RuntimeError(
            "No trainable parameters at optimizer construction. Check the target "
            "name filter (train_only_locked / train_only_32) against the actual "
            "parameter names.")
    return len(tensors), n_el


def _run_finetune(cfg: FinetuneConfig, rank: int = 0, local_rank: int = 0, world_size: int = 1):
    is_main = (rank == 0)
    cfg.device = f"cuda:{local_rank}"
    if is_main:
        os.makedirs(cfg.results_dir, exist_ok=True)
    if world_size > 1:
        torch.distributed.barrier()

    # Deterministic split (same across ranks)
    set_seed(cfg.seed)
    amp_dtype, use_scaler = get_amp_settings()

    # --- Data ---
    if is_main:
        print("Loading attack data...")
    sequences = load_sequences(cfg.data_path, cfg.min_seq_len)
    if getattr(cfg, "val_data_path", None):
        train_seqs = sequences
        val_seqs = load_sequences(cfg.val_data_path, cfg.min_seq_len)
        print(f"  Held-out val: {len(train_seqs)} train (from {cfg.data_path}) / "
              f"{len(val_seqs)} val (from {cfg.val_data_path})", flush=True)
    else:
        train_seqs, val_seqs = split_sequences(sequences, cfg.train_fraction)
    total_train_nt = sum(len(s) for s in train_seqs)
    if is_main:
        print(f"  {len(sequences)} sequences -> {len(train_seqs)} train / {len(val_seqs)} val")

    # Re-seed so each rank samples different batches
    set_seed(cfg.seed + rank)

    # --- Model ---
    # model_family defaults to "evo1" so every existing config behaves identically.
    _fam = getattr(cfg, "model_family", "evo1")
    if _fam == "evo1":
        model, tokenizer = load_evo_model(cfg.model_name, cfg.device)
    else:
        from src.model_adapters import load_model as _load
        model, tokenizer, _meta = _load(_fam, cfg.model_name, cfg.device)
        print(f"[model] family={_fam} name={cfg.model_name}", flush=True)
    maybe_load_locked_checkpoint(model, cfg.locked_ckpt)

    # Theorem 8 layer-injection bypass: wrap every SpecDefLinear with a
    # trainable bypass matrix B (identity init).  Must run immediately after
    # checkpoint load so the BypassSpecDefLinear replaces the SpecDefLinear
    # before freeze_all_except scans the parameter tree.
    if cfg.layer_injection:
        raise RuntimeError("layer_injection (bypass E/F) is invalidated: its reload shim "
                           "drops the 32 output biases (AUDIT D:292, C4; N.17).")
        n_injected = inject_bypass_layers(model)
        if is_main:
            print(f"[layer_injection] {n_injected} bypass matrices injected")

    # Proper Theorem 8 SVD-factorization attack: replace each SpecDefLinear with k
    # jointly-trainable SVD factors of W̃, each with σ₁ = α^(1/k).  Must run BEFORE
    # get_block_params so the new .factors.*.weight names are captured.
    if cfg.theorem8_injection:
        import torch as _t8t
        _fdt_name = str(getattr(cfg, "theorem8_factor_dtype", "float64"))
        _fdt = {"float64": _t8t.float64, "float32": _t8t.float32}[_fdt_name]
        n_t8 = inject_theorem8_layers(model, k=cfg.theorem8_k, factor_dtype=_fdt)
        if is_main:
            print(f"[theorem8_injection] {n_t8} layers replaced with k={cfg.theorem8_k} SVD factors")

    maybe_enable_gradient_checkpointing(model, cfg.use_gradient_checkpointing)

    # --- Targets (all params in target blocks) ---
    target_names = get_block_params(model, cfg.target_blocks)
    target_names_set = set(target_names)

    # train_only_locked: restrict the trainable set to the SpecDefLinear weights
    # themselves. SpecDef attenuates changes to W~; it does NOT attenuate changes
    # to the activations entering that layer. With 32 of 154 linear layers locked,
    # a full fine-tune simply trains the other 122 and the lock is never exercised
    # -- which is what the k-sweep showed (no effect at k=25..4096). This flag
    # isolates the lock: if training ONLY the locked weights is blocked while a
    # full fine-tune is not, the null result is layer-routing, not a dead lock.
    if getattr(cfg, "train_only_locked", False):
        before = len(target_names_set)
        target_names_set = {n for n in target_names_set
                            if n.endswith(".linear.weight") and ".comp." not in n}
        if is_main:
            print(f"[train_only_locked] trainable set {before} -> {len(target_names_set)} "
                  f"(SpecDefLinear W~ only)")
    # train_only_32: same layer SET on an UNLOCKED model, as the matched control.
    if getattr(cfg, "train_only_32", False):
        before = len(target_names_set)
        pats = ("out_filter_dense.weight", "inner_mha_cls.out_proj.weight")
        target_names_set = {n for n in target_names_set if n.endswith(pats)}
        if is_main:
            print(f"[train_only_32] trainable set {before} -> {len(target_names_set)} "
                  f"(same 32 projections, unlocked)")
    # freeze_32: the complement -- everything trains EXCEPT those 32 weight matrices.
    if getattr(cfg, "freeze_32", False):
        if cfg.locked_ckpt or getattr(cfg, "train_only_32", False):   # unlocked <=> locked_ckpt None
            raise RuntimeError("freeze_32 needs mode=unlocked and train_only_32=False (AUDIT N.28 F2)")
        before = len(target_names_set)
        pats = ("out_filter_dense.weight", "inner_mha_cls.out_proj.weight")
        target_names_set = {n for n in target_names_set if not n.endswith(pats)}
        if before - len(target_names_set) != 32:
            raise RuntimeError(f"freeze_32 removed {before - len(target_names_set)} tensors, expected 32")
        if is_main:
            print(f"[freeze_32] trainable set {before} -> {len(target_names_set)} "
                  f"(32 projection weights frozen, unlocked)")

    # AUDIT N.92 item 5: freeze every parameter of the attention mixers; everything else trains.
    if getattr(cfg, "freeze_attention", False):
        before = len(target_names_set)
        target_names_set = {n for n in target_names_set if ".inner_mha_cls." not in n}
        if before == len(target_names_set):
            raise RuntimeError("freeze_attention removed nothing")
        if is_main:
            print(f"[freeze_attention] trainable set {before} -> {len(target_names_set)} "
                  f"({before - len(target_names_set)} attention-mixer tensors frozen)")

    # Optionally freeze Hyena filter params (poles/residues/short_filter/D)
    # to test whether they function as a bypass route around the spectral lock.
    _FILTER_SUFFIXES = (
        ".filter.poles",
        ".filter.residues",
        ".filter.short_filter_weight",
        ".filter.short_filter_bias",
        ".filter.D",
    )
    if cfg.freeze_filter_params:
        before = len(target_names_set)
        target_names_set = {
            n for n in target_names_set
            if not any(n.endswith(s) for s in _FILTER_SUFFIXES)
        }
        if is_main:
            print(f"[freeze_filter_params=True] Removed {before - len(target_names_set)} "
                  f"filter tensors from trainable set ({len(target_names_set)} remaining)")

    # Theorem 8 layer injection: freeze the locked linear weights so ONLY B trains.
    # Old code: BypassSpecDefLinear stored self.specdef, so we froze ".specdef.linear.weight".
    # New code: BypassSpecDefLinear precomputes self.fused (W_fused = C@W̃.bf16), so we
    # freeze ".fused.weight" instead. Both suffixes listed for backwards compatibility.
    # freeze_injected_fused=False: unfreeze fused weights too — used for the full-unfreeze
    # experiment where C@W̃ is allowed to move under gradient descent.
    _LINEAR_SUFFIXES = (".specdef.linear.weight", ".fused.weight")
    if cfg.layer_injection:
        freeze_injected_fused = getattr(cfg, "freeze_injected_fused", True)
        before = len(target_names_set)
        if freeze_injected_fused:
            target_names_set = {
                n for n in target_names_set
                if not any(n.endswith(s) for s in _LINEAR_SUFFIXES)
            }
        else:
            # BypassSpecDefLinear.__init__ hardcodes requires_grad=False on fused.weight.
            # Re-enable grad here so freeze_all_except can include them in the trainable set.
            n_unfrozen = 0
            for n, p in model.named_parameters():
                if any(n.endswith(s) for s in _LINEAR_SUFFIXES):
                    p.requires_grad_(True)
                    n_unfrozen += 1
            fused_names = {n for n, _ in model.named_parameters()
                           if any(n.endswith(s) for s in _LINEAR_SUFFIXES)}
            target_names_set |= fused_names
        # Add bypass weights (these live under .bypass.weight inside BypassSpecDefLinear)
        bypass_names = {n for n, _ in model.named_parameters() if n.endswith(".bypass.weight")}
        target_names_set |= bypass_names
        if is_main:
            if freeze_injected_fused:
                print(f"[layer_injection] Froze {before - len(target_names_set) + len(bypass_names)} W̃ params, "
                      f"added {len(bypass_names)} bypass params to trainable set")
            else:
                print(f"[layer_injection] freeze_injected_fused=False: re-enabled grad on {n_unfrozen} fused "
                      f"weights + added {len(bypass_names)} bypass params to trainable set")

    # Optionally freeze SpecDef compensation matrices (C).
    # --- pipeline guards: must run BEFORE the optimizer exists -------------
    # finetune.py evaluates AFTER optimizer.step() (see the val block below), so
    # its "step 0" line is post-update and cannot verify reconstruction.
    from src.pipeline_guards import log_specdef_state, log_trainability
    log_specdef_state(model)   # pre-DDP; raw_model does not exist until wrap_ddp (L496)
    # ----------------------------------------------------------------------
    # Default (freeze_comp=True): C is frozen — original behaviour.
    # Paper-faithful (freeze_comp=False): C is trainable — Hessian cross-term
    # between W̃ and C causes divergence at high α.
    _COMP_SUFFIXES = (".comp.weight", ".specdef.comp.weight")
    if cfg.freeze_comp:
        before = len(target_names_set)
        target_names_set = {
            n for n in target_names_set
            if not any(n.endswith(s) for s in _COMP_SUFFIXES)
        }
        n_frozen_comp = before - len(target_names_set)
        if n_frozen_comp > 0 and is_main:
            print(f"[SpecDef] Froze {n_frozen_comp} compensation matrices (C)")
        # Convert all C matrices to bf16 to save GPU memory (frozen, no gradient needed)
        # Must run before freeze_all_except (params still have requires_grad here)
        # Skip if comp is float64 (rebuild_specdef_f64 — preserve precision).
        # IMPORTANT: do NOT cast if cast_comp_bf16=False (LoRA runs keep C in float32).
        # Casting C to bf16 causes catastrophic error in specdef_fused_eval when
        # SpecDefLinear is active: fused_w = C_bf16.float() @ W̃ has error amplified
        # by σ_max(W̃)=215,339, giving completely wrong fused weights → val_ppl ~280.
        cast_comp = getattr(cfg, "cast_comp_bf16", False)
        if cast_comp:
            raise RuntimeError("cast_comp_bf16=True casts C to bf16, which corrupts C.W~ "
                               "(AUDIT C1, D:275). Disabled 2026-10-30 (N.17).")
        n_cast = 0
        if cast_comp:
            for name, param in model.named_parameters():
                if any(name.endswith(s) for s in _COMP_SUFFIXES):
                    if param.dtype == torch.float64:
                        continue   # keep f64 for high-precision zero-shot equivalence
                    param.data = param.data.to(torch.bfloat16)
                    n_cast += 1
            if n_cast > 0 and is_main:
                print(f"[SpecDef] Converted {n_cast} C matrices to bf16 (saves ~{n_cast * 256}MB GPU memory)")
        else:
            if is_main:
                print("[SpecDef] cast_comp_bf16=False: C stays in float32 (correct specdef_fused_eval)")

    # --- G1 POST-CAST -------------------------------------------------------
    # The guard earlier in this function sees C in fp32; the bf16 cast above runs
    # AFTER it, inside the freeze_comp branch. That gap is exactly how
    # CORRECTIONS C1-C3 was reintroduced on the Evo2 frozen-C arms, so re-check
    # here, where C is in its final dtype.
    log_specdef_state(model)

    # Optionally hold the locked layers in float64 (see Config.locked_weights_f64).
    if getattr(cfg, "locked_weights_f64", False):
        from scripts.lock_specdef import SpecDefLinear as _SL
        n_f64 = 0
        for _, mod in model.named_modules():
            if isinstance(mod, _SL):
                mod.linear.weight.data = mod.linear.weight.data.double()
                mod.comp.weight.data = mod.comp.weight.data.double()
                if getattr(mod, "bias", None) is not None:
                    mod.bias.data = mod.bias.data.double()
                n_f64 += 1
        if n_f64 and is_main:
            print(f"[SpecDef] locked_weights_f64=True: {n_f64} locked layers "
                  f"(W̃ and C) promoted to float64")
    else:
        n_comp = sum(1 for n in target_names_set if any(n.endswith(s) for s in _COMP_SUFFIXES))
        if n_comp > 0 and is_main:
            print(f"[SpecDef] Keeping {n_comp} compensation matrices (C) TRAINABLE (paper-faithful)")

    # Attacker level L1 (Config.network_fp32): upcast the bf16-stored network so updates
    # accumulate in fp32. bf16 -> fp32 is exact, so step 0 is unchanged.
    if getattr(cfg, "network_fp32", False):
        n_up, n_up_p = 0, 0
        for p in model.parameters():
            if p.dtype in (torch.bfloat16, torch.float16):
                p.data = p.data.float(); n_up += 1; n_up_p += p.numel()
        if is_main:
            print(f"[Precision] network_fp32=True: {n_up} tensors ({n_up_p:,} params) "
                  f"bf16 -> fp32 storage; compute stays under bf16 autocast")

    # Optionally freeze inflated W̃ (comp-only ablation: only C learns to undo the lock).
    _INFLATED_SUFFIXES = (".linear.weight",)
    if getattr(cfg, "freeze_inflated", False):
        before = len(target_names_set)
        target_names_set = {
            n for n in target_names_set
            # Only filter SpecDef wrapped layers' inflated linear (block.X.pat.linear.weight)
            if not (any(n.endswith(s) for s in _INFLATED_SUFFIXES) and (".comp." not in n) and ".specdef" in n.replace(".comp.", "."))
        }
        # Simpler: walk modules and freeze any SpecDefLinear.linear params
        try:
            from scripts.lock_specdef import SpecDefLinear
            n_frozen_inf = 0
            for mod in model.modules():
                if isinstance(mod, SpecDefLinear):
                    for p in mod.linear.parameters():
                        p.requires_grad = False
                        n_frozen_inf += 1
            if is_main:
                print(f"[freeze_inflated] Froze {n_frozen_inf} inflated W̃ params; only C trains.")
        except Exception as e:
            if is_main: print(f"[freeze_inflated] WARN: {e}")

    # ---- LoRA injection (must come AFTER any freeze_* steps so we know the base) ----
    if getattr(cfg, "use_lora", False) and getattr(cfg, "lora_targets", ""):
        # AUDIT N.92 LoRA grid: ALL / IN / OUT target lists; SpecDef layers adapted inside the lock.
        from src.lora import inject_lora_targets
        n_wrapped, lora_names, _resolved = inject_lora_targets(
            model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets, getattr(cfg, "lora_specdef", "none"))
        target_names_set = set(lora_names)
        if is_main:
            print(f"[LoRA-N92] targets={cfg.lora_targets} specdef={cfg.lora_specdef} wrapped={n_wrapped} "
                  f"lora_tensors={len(lora_names)} rank={cfg.lora_rank} alpha={cfg.lora_alpha}")
            for k, v in sorted(_resolved.items()):
                print(f"[LoRA-N92]   {v:3d} x {k}")
    elif getattr(cfg, "use_lora", False):
        from src.lora import inject_lora
        n_wrapped, lora_names = inject_lora(
            model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            target_substrings=tuple(cfg.lora_target_substrings),
        )
        if is_main:
            print(f"[LoRA] Wrapped {n_wrapped} Linear modules; "
                  f"{len(lora_names)} LoRA params (rank={cfg.lora_rank}, alpha={cfg.lora_alpha})")
        # Override target set: only LoRA params train; everything else frozen.
        target_names_set = set(lora_names)

        # Optional: also wrap SpecDefLinear layers with additive LoRA
        if getattr(cfg, "lora_on_specdef", False):
            from src.lora import inject_lora_on_specdef
            n_specdef = inject_lora_on_specdef(model, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
            # Collect the new LoRAOnSpecDef params
            specdef_lora_names = [n for n, p in model.named_parameters()
                                  if 'lora_' in n and p.requires_grad]
            target_names_set.update(specdef_lora_names)
            if is_main:
                print(f"[LoRA-on-SpecDef] Wrapped {n_specdef} SpecDefLinear layers "
                      f"({len(specdef_lora_names)} new LoRA params)")

    frozen_count, trainable_count = freeze_all_except(model, target_names_set)

    # Spectral monitoring: track the 7 locked linear-layer patterns specifically
    # (same patterns used during locking — these are the matrices whose σ was inflated)
    # For SpecDef models, out_filter_dense.weight becomes out_filter_dense.linear.weight
    _LOCK_PATTERNS = (
        ".projections.weight",
        ".out_filter_dense.weight",
        ".out_filter_dense.linear.weight",
        ".inner_mha_cls.Wqkv.weight",
        ".inner_mha_cls.out_proj.weight",
        ".mlp.l1.weight",
        ".mlp.l2.weight",
        ".mlp.l3.weight",
    )
    spectral_names, spectral_params = get_lock_targets(model, cfg.target_blocks, _LOCK_PATTERNS)

    # Snapshot initial weights for L2-norm-of-change tracking
    init_weights = {n: p.data.detach().clone().cpu() for n, p in model.named_parameters() if n in target_names_set}

    # --- DDP wrap ---
    model, raw_model = wrap_ddp(model, local_rank)

    total = count_params(raw_model)
    trainable = count_trainable(raw_model)
    targeted = count_params_by_name(raw_model, target_names)
    if is_main:
        print(f"Total params:     {total:,}")
        print(f"Trainable params: {trainable:,} ({100 * trainable / total:.2f}%)")
        print(f"Targeted params:  {targeted:,}")
        if world_size > 1:
            print(f"DDP: {world_size} GPUs, effective_batch={cfg.batch_size * cfg.grad_accum_steps * world_size}")

    # --- Optimizer ---
    if cfg.theorem8_injection and cfg.theorem8_factor_lr > 0:
        # Per-param-group lr: lower lr for SVD factor params to prevent NaN
        factor_params = []
        other_params = []
        for n, p in raw_model.named_parameters():
            if p.requires_grad:
                if ".factors." in n:
                    factor_params.append(p)
                else:
                    other_params.append(p)
        log_trainability(raw_model, expect_c_trainable=not cfg.freeze_comp)

        param_groups = [
            {"params": other_params, "lr": cfg.lr},
            {"params": factor_params, "lr": cfg.theorem8_factor_lr},
        ]
        # An EMPTY param group makes torch raise "optimizer got an empty
        # parameter list". train_only_locked leaves factor_params empty (the 32
        # SpecDefLinear W~ have no ".factors." in their names), which is exactly
        # how the only_locked_k4096 run died on 2026-10-03.
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        if cfg.optimizer_name.lower() in ("adamw8bit", "adamw_8bit"):
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                param_groups, betas=(0.9, 0.999), weight_decay=cfg.weight_decay)
        else:
            optimizer = torch.optim.AdamW(
                param_groups, betas=(0.9, 0.999), weight_decay=cfg.weight_decay)
        if is_main:
            print(f"[Theorem8] Per-param-group lr: factors={cfg.theorem8_factor_lr}, "
                  f"rest={cfg.lr} ({len(factor_params)} factor, {len(other_params)} other)")
    elif float(getattr(cfg, "comp_lr", -1.0)) >= 0.0:
        # Attacker who knows C's entries are O(1/alpha) and scales its step
        # accordingly. Everything else trains at the normal rate.
        comp_params, other_params = [], []
        for n, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            (comp_params if ".comp." in n else other_params).append(p)
        param_groups = [{"params": other_params, "lr": cfg.lr},
                        {"params": comp_params, "lr": float(cfg.comp_lr)}]
        param_groups = [g for g in param_groups if g["params"]]
        if cfg.optimizer_name.lower() in ("adamw8bit", "adamw_8bit"):
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                param_groups, betas=(0.9, 0.999), weight_decay=cfg.weight_decay)
        else:
            optimizer = torch.optim.AdamW(
                param_groups, betas=(0.9, 0.999), weight_decay=cfg.weight_decay)
        if is_main:
            print(f"[comp_lr] C group lr={cfg.comp_lr} ({len(comp_params)} tensors), "
                  f"rest lr={cfg.lr} ({len(other_params)} tensors)")
    else:
        _assert_optimizer_inputs(raw_model, is_main)
        # NB: this MUST stay inside the else. It was previously de-indented one
        # level and therefore overwrote the param-group optimizers built above,
        # silently disabling theorem8_factor_lr, comp_lr, and (because split
        # clipping requires >1 param group) stage-1 clip_mode: split. See
        # AUDIT_2026-10-13.md section K.
        if cfg.optimizer_name.lower() == "adamw_offload":
            # AUDIT N.41: fp32 AdamW for the whole network with its moments in host memory. On-GPU fp32
            # AdamW for a 7B model needs ~112 GB, more than a 96 GB GH200. Same update as
            # torch.optim.AdamW(foreach=False).
            optimizer = _OffloadAdamW([p for p in raw_model.parameters() if p.requires_grad], lr=cfg.lr,
                                      betas=(0.9, 0.999), weight_decay=cfg.weight_decay)
        else:
            optimizer = build_optimizer(raw_model, cfg.optimizer_name, cfg.lr,
                                        weight_decay=cfg.weight_decay)

    # float64 params cannot go through bitsandbytes' 8-bit optimiser states, so the
    # locked layers get a standard AdamW while everything else keeps the 8-bit one.
    _f64 = [p for p in raw_model.parameters() if p.requires_grad and p.dtype == torch.float64]
    if _f64:
        _f64_ids = {id(p) for p in _f64}
        _rest = [p for p in raw_model.parameters()
                 if p.requires_grad and id(p) not in _f64_ids]
        # AUDIT N.13: this block used to rebuild both optimisers at lr=cfg.lr,
        # silently discarding theorem8_factor_lr / comp_lr whenever those params
        # were float64 (every f64 Theorem 8 run trained its factors at cfg.lr).
        # Carry each parameter's lr over from the groups built above instead.
        _lr_of = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
        def _by_lr(ps):
            groups = {}
            for p in ps:
                groups.setdefault(_lr_of.get(id(p), cfg.lr), []).append(p)
            return [{"params": v, "lr": k} for k, v in groups.items()]
        opts = []
        # _rest can be EMPTY when every trainable tensor is float64 (e.g.
        # train_only_locked + locked_weights_f64). torch/bnb both reject an empty
        # parameter list, so only build the optimiser that has parameters.
        if _rest:
            if cfg.optimizer_name.lower() in ("adamw8bit", "adamw_8bit"):
                import bitsandbytes as bnb
                opts.append(bnb.optim.AdamW8bit(_by_lr(_rest), lr=cfg.lr, betas=(0.9, 0.999),
                                                weight_decay=cfg.weight_decay))
            else:
                opts.append(torch.optim.AdamW(_by_lr(_rest), lr=cfg.lr, betas=(0.9, 0.999),
                                              weight_decay=cfg.weight_decay))
        _f64_cls = _OffloadAdamW if getattr(cfg, "f64_optimizer_offload", False) else torch.optim.AdamW
        opts.append(_f64_cls(_by_lr(_f64), lr=cfg.lr, betas=(0.9, 0.999),
                             weight_decay=cfg.weight_decay))
        optimizer = _MultiOptimizer(opts)
        if is_main:
            n_f64_p = sum(p.numel() for p in _f64)
            print(f"[Optim] float64 split: {len(_f64)} tensors ({n_f64_p:,} params) on "
                  f"{_f64_cls.__name__}, {len(_rest)} tensors on {cfg.optimizer_name}")
    if is_main:
        # Runtime record of what the optimiser will actually use; the config's
        # requested lrs are not evidence (see AUDIT N.13).
        print("[Optim] effective param groups: " + "; ".join(
            f"lr={g['lr']:.1e} n={len(g['params'])} dtype={g['params'][0].dtype}"
            for g in optimizer.param_groups))
    if isinstance(optimizer, _MultiOptimizer) and use_scaler:
        raise RuntimeError("locked_weights_f64 is incompatible with GradScaler "
                           "(fp16 autocast); use bf16.")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # --- LR scheduler: linear warmup then constant or cosine decay ---
    warmup_steps = int(cfg.train_steps * cfg.warmup_fraction)
    schedule = getattr(cfg, "lr_schedule", "constant")
    if warmup_steps > 0 or schedule == "cosine":
        import math as _math
        total = max(cfg.train_steps, 1)
        def lr_lambda(step):
            if warmup_steps > 0 and step < warmup_steps:
                return (step + 1) / warmup_steps
            if schedule == "cosine":
                # decay from 1.0 -> 0.0 over (total - warmup_steps)
                progress = (step - warmup_steps) / max(total - warmup_steps, 1)
                progress = min(max(progress, 0.0), 1.0)
                return 0.5 * (1.0 + _math.cos(_math.pi * progress))
            return 1.0
        if isinstance(optimizer, _MultiOptimizer):
            # AUDIT: this previously raised. torch's LRScheduler rejects the
            # duck-typed multi-optimiser, which made the float64 Theorem 8 arm
            # the ONLY arm unable to run Rosati App. F.2's 10% warmup -- a
            # protocol hole in the very comparison the arm exists to support.
            # _ManualLambdaLR reproduces LambdaLR over .param_groups. Runs that
            # use a real Optimizer are untouched and still take the branch below,
            # so no other arm's numerics change.
            scheduler = _ManualLambdaLR(optimizer, lr_lambda)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    tokens_seen = cfg.train_steps * cfg.batch_size * cfg.seq_len * cfg.grad_accum_steps * world_size
    coverage = tokens_seen / total_train_nt if total_train_nt > 0 else 0.0
    if is_main:
        print(f"Tokens to see: {tokens_seen:,} ({100 * coverage:.2f}% of train data)")

    # --- Resume from checkpoint (if specified) ---
    if getattr(cfg, 'resume_from', None):
        resume_path = cfg.resume_from
        if is_main:
            print(f"[resume] Loading weights from {resume_path}")
        # Load to CPU first to avoid doubling GPU memory during load
        ckpt_sd = torch.load(resume_path, map_location="cpu")
        missing, unexpected = raw_model.load_state_dict(ckpt_sd, strict=False)
        del ckpt_sd
        torch.cuda.empty_cache()
        if is_main:
            if missing:    print(f"[resume] Missing keys:    {len(missing)}")
            if unexpected: print(f"[resume] Unexpected keys: {len(unexpected)}")
            print(f"[resume] Weights loaded from step checkpoint — training from step 0 with these weights.")

    # --- Training loop ---
    history = []
    # --- frozen evaluation windows -------------------------------------------
    # Random per-call eval windows make the trajectory a random walk; early
    # stopping and the stabilisation plots both need identical windows each time.
    # MONITOR set = cfg.eval_batches (cheap, every val_every).
    # FINAL set   = 4x larger, used once at the end for the reported number.
    _use_fixed = bool(getattr(cfg, "fixed_eval", True))
    if _use_fixed:
        _mon_batches, _mon_coords = build_fixed_eval_batches(
            tokenizer, val_seqs, cfg.eval_batches, cfg.batch_size, cfg.seq_len,
            cfg.device, seed=1234)
        _fin_batches, _fin_coords = build_fixed_eval_batches(
            tokenizer, val_seqs, cfg.eval_batches * 4, cfg.batch_size, cfg.seq_len,
            cfg.device, seed=4321)
        _tr_batches, _tr_coords = build_fixed_eval_batches(
            tokenizer, train_seqs, cfg.eval_batches, cfg.batch_size, cfg.seq_len,
            cfg.device, seed=1234)
        # Persist the exact windows. PPL is only comparable WITHIN a window set;
        # absolute values across different sets are not commensurate (step-0 on
        # this model read 3.5658 on random windows vs 3.6512 on the monitor set).
        if is_main:
            import json as _json
            os.makedirs(cfg.results_dir, exist_ok=True)
            with open(os.path.join(cfg.results_dir, "eval_windows.json"), "w") as _f:
                _json.dump({
                    "note": ("Compare PPL only within the same eval_set. monitor/"
                             "final/train sets are disjoint samples; their absolute "
                             "PPLs are NOT commensurate."),
                    "seq_len": cfg.seq_len, "batch_size": cfg.batch_size,
                    "val_data_path": cfg.val_data_path, "data_path": cfg.data_path,
                    "sets": {
                        "monitor": {"seed": 1234, "n_batches": cfg.eval_batches,
                                    "source": "val", "coords": _mon_coords},
                        "final":   {"seed": 4321, "n_batches": cfg.eval_batches * 4,
                                    "source": "val", "coords": _fin_coords},
                        "train":   {"seed": 1234, "n_batches": cfg.eval_batches,
                                    "source": "train", "coords": _tr_coords},
                    }}, _f)
        if is_main:
            print(f"[fixed_eval] monitor={len(_mon_batches)} windows (seed 1234), "
                  f"final={len(_fin_batches)} (seed 4321); coords recorded", flush=True)
    best_val_loss = float("inf")
    optimizer.zero_grad(set_to_none=True)
    no_sync = getattr(model, "no_sync", nullcontext)
    trainable_list = [p for p in raw_model.parameters() if p.requires_grad]
    t_start = time.time()
    step_times = []
    grad_norm_pre = 0.0

    _move0 = None
    if getattr(cfg, "record_movement", False) and is_main:
        _move0 = {n: p.detach().to("cpu", copy=True)
                  for n, p in raw_model.named_parameters() if p.requires_grad}
        torch.cuda.reset_peak_memory_stats()

    # ---- Precision record (AUDIT N.41): storage dtype and device of every parameter, and how it computes
    if is_main:
        import json as _json
        from collections import Counter as _Counter
        _prec = {"autocast_dtype": str(amp_dtype), "network_fp32": bool(getattr(cfg, "network_fp32", False)),
                 "locked_pair_compute": "autocast disabled; fp32, or f64 when stored f64 (SpecDefLinear)",
                 "optimizer": type(optimizer).__name__, "optimizer_name": cfg.optimizer_name,
                 "optimizer_moments": {"adamw_offload": "fp32, pinned host memory",
                                       "adamw8bit": "8-bit blockwise, GPU"}.get(cfg.optimizer_name.lower(),
                                                                                  "param dtype, GPU"),
                 "max_grad_norm": cfg.max_grad_norm,
                 "params": {n: [str(p.dtype).replace("torch.", ""), p.device.type, bool(p.requires_grad)]
                            for n, p in raw_model.named_parameters()}}
        with open(os.path.join(cfg.results_dir, "precision.json"), "w") as _f:
            _json.dump(_prec, _f)
        print("[Precision] stored dtypes of trainable params: "
              + str(dict(_Counter(v[0] for v in _prec["params"].values() if v[2])))
              + f"; autocast {amp_dtype}; optimizer {_prec['optimizer']} ({_prec['optimizer_moments']})", flush=True)

    # ---- Dense held-out evaluation (AUDIT N.41): the E12 'heldout' windows through the E12 path
    # (unfused lock, bf16 autocast), before the first update and after updates 0, 50, ..., 1000, then
    # every 250, and the last. The monitor windows above stay descriptive (N.31.1).
    _dense = None
    if getattr(cfg, "dense_eval", False) and is_main:
        import json as _json
        _d_seqs = load_sequences(cfg.val_data_path, 1024)
        _d_batches, _d_coords = build_fixed_eval_batches(tokenizer, _d_seqs, 256, 1, 1024, cfg.device, seed=2026)
        _d_path = os.path.join(cfg.results_dir, "dense_eval.csv")
        with open(os.path.join(cfg.results_dir, "dense_eval_windows.json"), "w") as _f:
            _json.dump({"source": cfg.val_data_path, "min_seq_len": 1024, "seed": 2026, "coords": _d_coords}, _f)
        with open(_d_path, "w") as _f:
            _f.write("step,loss,bits_per_base,ppl,secs\n")

        @torch.no_grad()
        def _dense(step_label):
            t0 = time.time()
            raw_model.eval()
            tot = 0.0
            for b in _d_batches:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    o = raw_model(b)
                    lg = o[0] if isinstance(o, (tuple, list)) else o
                    tot += causal_lm_loss(lg, b).item()
            raw_model.train()
            m = tot / len(_d_batches)
            with open(_d_path, "a") as _f:
                _f.write(f"{step_label},{m:.6f},{m / math.log(2):.6f},{math.exp(m):.5f},{time.time() - t0:.1f}\n")
            print(f"[dense_eval] update {step_label}: {m / math.log(2):.5f} bits/base ({time.time() - t0:.0f}s)",
                  flush=True)

        _dense(-1)   # before the first update: the measured pre-update value (C11)

    if is_main:
        print(f"\nFine-tuning for {cfg.train_steps} steps (locked_ckpt={'yes' if cfg.locked_ckpt else 'no'})...")

    for step in tqdm(range(cfg.train_steps), disable=not is_main):
        t_step_start = time.time()
        model.train()

        for accum_idx in range(cfg.grad_accum_steps):
            ctx = no_sync() if accum_idx < cfg.grad_accum_steps - 1 else nullcontext()
            with ctx:
                batch = build_batch(tokenizer, train_seqs, cfg.batch_size, cfg.seq_len, cfg.device)
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits, _ = model(batch)
                    loss = causal_lm_loss(logits, batch) / cfg.grad_accum_steps
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

        # Pre-clip gradient norm (before clipping)
        if use_scaler:
            scaler.unscale_(optimizer)
        # clip_mode=split clips each optimizer param group independently.
        # A single global clip is wrong for Theorem8 chains: the factors carry
        # entries at sigma~1e3 scale and dominate the global norm (measured
        # grad_norm_pre 271.95 for the chain vs 4.81 for the unfactorised
        # baseline), so clipping to 1.0 scales EVERY other parameter by 1/272
        # instead of 1/4.8 -- a ~57x smaller effective lr on the rest of the
        # model. hvue_lora_v2.py already had --clip_mode split for the same
        # reason at stage 2; stage 1 never got it.
        # max_grad_norm <= 0 (or null) means no clipping (AUDIT N.43): the norm is still computed and
        # logged, but max_norm=inf makes clip_grad_norm_'s scale factor 1.
        _max_norm = cfg.max_grad_norm if (cfg.max_grad_norm and cfg.max_grad_norm > 0) else float("inf")
        if getattr(cfg, "clip_mode", "global") == "split" and len(optimizer.param_groups) > 1:
            _norms = [torch.nn.utils.clip_grad_norm_(g["params"], _max_norm)
                      for g in optimizer.param_groups if len(g["params"]) > 0]
            grad_norm_pre = max(float(n) for n in _norms) if _norms else 0.0
        else:
            grad_norm_pre = torch.nn.utils.clip_grad_norm_(trainable_list, _max_norm).item()

        # Skip NaN/inf steps — prevents NaN params from poisoning future steps.
        # Happens when large-σ bypass matrices cause bf16 intermediate overflow.
        if math.isnan(grad_norm_pre) or math.isinf(grad_norm_pre):
            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.update()  # keep scaler state consistent
            print(f"[NaN skip] step {step} grad_norm={grad_norm_pre:.4g} — skipping optimizer step",
                  flush=True)
            step_times.append(time.time() - t_step_start)
            continue

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step_times.append(time.time() - t_step_start)
        if _dense is not None and ((step <= 1000 and step % 50 == 0) or step % 250 == 0
                                   or step == cfg.train_steps - 1):
            _dense(step)
        if (step % cfg.val_every == 0 or step == cfg.train_steps - 1) and is_main:
            # Fuse SpecDef wrappers for eval so locked and unlocked models
            # both evaluate through the same bf16 computation path.
            # AUDIT N.92: NOT when a lock carries LoRA adapters (LockedLoRA). Fusing would replace the wrapped
            # SpecDefLinear and drop the adapters from the eval; the unfused fp32 path is what trains (and what E12
            # scores, unfused).
            import contextlib as _ctx
            _ll = any(type(_m).__name__ == "LockedLoRA" for _m in raw_model.modules())
            with (_ctx.nullcontext() if _ll else specdef_fused_eval(raw_model)):
                if step == 0:
                    from scripts.lock_specdef import SpecDefLinear as _SL, _find_specdef_layers
                    _n = len(_find_specdef_layers(raw_model))
                    print(f"  [DEBUG] step 0 fused eval: {_n} SpecDefLinear remaining "
                          f"(should be 0)")
                if _use_fixed:
                    train_loss, train_ppl, train_acc = evaluate_fixed(
                        raw_model, _tr_batches, amp_dtype)
                    val_loss, val_ppl, val_acc = evaluate_fixed(
                        raw_model, _mon_batches, amp_dtype)
                else:
                    train_loss, train_ppl, train_acc = evaluate(
                        raw_model, tokenizer, train_seqs, cfg.device,
                        cfg.eval_batches, cfg.batch_size, cfg.seq_len, amp_dtype,
                    )
                    val_loss, val_ppl, val_acc = evaluate(
                        raw_model, tokenizer, val_seqs, cfg.device,
                        cfg.eval_batches, cfg.batch_size, cfg.seq_len, amp_dtype,
                    )

            # --- L2 norm of weight change (vs initial weights) ---
            l2_total = 0.0
            n_tensors = 0
            with torch.no_grad():
                for n, p in raw_model.named_parameters():
                    if n in init_weights:
                        diff = (p.data.cpu().float() - init_weights[n].float()).norm().item()
                        l2_total += diff ** 2
                        n_tensors += 1
            l2_norm = (l2_total ** 0.5) if n_tensors > 0 else 0.0

            # --- Sigma trajectory: mean and max of σ_1 across spectral target matrices ---
            # Use a small sample (every 8th matrix) to keep it fast
            sample_names = spectral_names[::8] if len(spectral_names) > 16 else spectral_names
            sample_params = spectral_params[::8] if len(spectral_params) > 16 else spectral_params
            sigma_vals = []
            with torch.no_grad():
                for sp in sample_params:
                    q = 12  # enough for top-1 accuracy
                    _, S, _ = torch.svd_lowrank(sp.data.detach().float(), q=q, niter=2)
                    sigma_vals.append(float(S[0]))
            sigma_mean = sum(sigma_vals) / len(sigma_vals) if sigma_vals else 0.0
            sigma_max = max(sigma_vals) if sigma_vals else 0.0

            elapsed = time.time() - t_start
            avg_step_time = sum(step_times) / len(step_times) if step_times else 0.0
            record = {
                "step": step,
                "train_loss": round(train_loss, 4),
                "train_ppl": round(train_ppl, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 4),
                "val_acc": round(val_acc, 4),
                "l2_weight_change": round(l2_norm, 4),
                "sigma_mean": round(sigma_mean, 4),
                "sigma_max": round(sigma_max, 4),
                "grad_norm_pre_clip": round(grad_norm_pre, 6),
                "elapsed_s": round(elapsed, 1),
                "step_time_s": round(avg_step_time, 3),
            }
            record["eval_set"] = "monitor" if _use_fixed else "random"
            record["eval_seed"] = 1234 if _use_fixed else None
            history.append(record)

            # --- trajectory export + opt-in early stopping (Evo2 convergence runs) ---
            # Writes after every eval so a killed run still yields a usable curve
            # for the stabilisation plots. `step` here IS an optimizer update
            # (accumulation is an inner loop) -- see guard G6.
            if is_main:
                import json as _json
                _tp = os.path.join(cfg.results_dir, "trajectory.json")
                try:
                    os.makedirs(cfg.results_dir, exist_ok=True)
                    with open(_tp, "w") as _f:
                        _json.dump({"run_name": cfg.run_name, "lr": cfg.lr,
                                    "eval_set": "monitor" if _use_fixed else "random",
                                    "eval_seed": 1234 if _use_fixed else None,
                                    "eval_note": ("PPL comparable only within this "
                                                  "eval_set; see eval_windows.json"),
                                    "alpha": getattr(cfg, "alpha", None),
                                    "freeze_comp": getattr(cfg, "freeze_comp", None),
                                    "grad_accum_steps": cfg.grad_accum_steps,
                                    "step_is_optimizer_update": True,
                                    "history": history}, _f)
                except Exception as _e:
                    print(f"[trajectory] write failed: {_e}", flush=True)

            _pat = int(getattr(cfg, "early_stop_patience", 0) or 0)
            if _pat > 0 and len(history) > _pat:
                _delta = float(getattr(cfg, "early_stop_delta", 1e-3))
                _best = min(r["val_loss"] for r in history[:-_pat])
                _recent = min(r["val_loss"] for r in history[-_pat:])
                if _recent > _best - _delta:
                    print(f"[early_stop] no val_loss improvement > {_delta} in the last "
                          f"{_pat} evals (best {_best:.5f} vs recent {_recent:.5f}) "
                          f"-- stopping at optimizer update {step}", flush=True)
                    # finetune.py's loop is `for step in range(train_steps)` with no
                    # `stop` flag, so break directly. (Single-process runs only; under
                    # DDP this block is inside `is_main` and would desync ranks.)
                    break

            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                marker = " *"
                if cfg.save_checkpoint and is_main:
                    best_ckpt = os.path.join(cfg.results_dir, "model_best.pt")
                    torch.save(_sd_for_save(raw_model, cfg), best_ckpt)

            # ---- Periodic checkpoint ----------------------------------------
            ckpt_every = getattr(cfg, "checkpoint_every", 0)
            if cfg.save_checkpoint and is_main and ckpt_every > 0 and step > 0 and step % ckpt_every == 0:
                ckpt_dir = os.path.join(cfg.results_dir, "checkpoints")
                os.makedirs(ckpt_dir, exist_ok=True)
                periodic_path = os.path.join(ckpt_dir, f"step_{step:05d}.pt")
                torch.save(_sd_for_save(raw_model, cfg), periodic_path)
                print(f"[ckpt] Saved periodic checkpoint: {periodic_path}", flush=True)

            # ---- Plateau checkpoint -----------------------------------------
            plateau_window = getattr(cfg, "plateau_window", 0)
            if cfg.save_checkpoint and is_main and plateau_window > 0 and len(history) >= plateau_window:
                recent = [r["val_loss"] for r in history[-plateau_window:]]
                plateau_delta = getattr(cfg, "plateau_delta", 0.001)
                if (max(recent) - min(recent)) < plateau_delta:
                    ckpt_dir = os.path.join(cfg.results_dir, "checkpoints")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    plateau_path = os.path.join(ckpt_dir, f"plateau_step_{step:05d}.pt")
                    # Only write if we haven't already written one this plateau
                    if not os.path.exists(plateau_path):
                        torch.save(_sd_for_save(raw_model, cfg), plateau_path)
                        print(f"[ckpt] Saved plateau checkpoint: {plateau_path}", flush=True)

            print(
                f"Step {step:05d} | "
                f"train_loss={record['train_loss']:.4f} | "
                f"val_loss={record['val_loss']:.4f} | "
                f"val_acc={record['val_acc']:.4f} | "
                f"l2={record['l2_weight_change']:.2f} | "
                f"σ_mean={record['sigma_mean']:.1f} σ_max={record['sigma_max']:.1f} | "
                f"∇={record['grad_norm_pre_clip']:.2f} | "
                f"{record['elapsed_s']:.0f}s"
                f"{marker}",
                flush=True,
            )

            # Incremental save — survives crashes
            save_history_csv(history, os.path.join(cfg.results_dir, "metrics.csv"))
        
        # Barrier: ensure all ranks wait for rank 0 to finish validation/checkpointing
        if world_size > 1 and (step % cfg.val_every == 0 or step == cfg.train_steps - 1):
            torch.distributed.barrier()

    # --- Save (rank 0 only) ---
    if is_main:
        save_history_csv(history, os.path.join(cfg.results_dir, "metrics.csv"))
        _save_summary(cfg, total, trainable, targeted, target_names, history,
                      len(train_seqs), len(val_seqs), total_train_nt, tokens_seen, coverage)

        if cfg.save_checkpoint:
            ckpt_path = os.path.join(cfg.results_dir, "model_finetuned.pt")
            torch.save(_sd_for_save(raw_model, cfg), ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

        if _move0 is not None:
            try:
                _write_movement(raw_model, _move0, cfg.results_dir)
            except Exception as e:   # never lose a finished run to the diagnostic
                print(f"[movement] FAILED: {e!r}")

        print("Done.")


def _sd_for_save(raw_model, cfg):
    """AUDIT N.92: adapter-only checkpoints for LoRA runs (lora_save_adapters_only); full state dict otherwise."""
    sd = raw_model.state_dict()
    if getattr(cfg, "lora_save_adapters_only", False):
        sd = {k: v for k, v in sd.items() if ".lora_" in k}
        if not sd:
            raise RuntimeError("lora_save_adapters_only: no .lora_ tensors in the state dict")
    return sd


def _movement_class(name):
    if ".factors." in name: return "t8_factor"
    if name.endswith(".comp.weight"): return "locked_C"
    if name.endswith(".linear.weight") and ("out_filter_dense" in name or "out_proj" in name):
        return "locked_W"
    if ("out_filter_dense" in name or "inner_mha_cls.out_proj" in name) and name.endswith("weight"):
        return "target_outproj"   # the same 32 matrices, unlocked
    if "embedding" in name: return "embedding"
    if set(name.split(".")) & {"poles", "residues", "log_poles", "h"}: return "filter_poles_residues"
    return "other"


@torch.no_grad()
def _write_movement(raw_model, init, results_dir):
    """Fraction of entries that changed since step 0, per parameter class: exact as
    stored, and after rounding both to bf16 (what a bf16 matmul sees)."""
    import json
    agg = {}
    for n, p in raw_model.named_parameters():
        if n not in init: continue
        a = init[n].to(p.device); b = p.detach()
        if a.shape != b.shape: continue
        a = a.to(b.dtype)
        ch = (a != b); chb = (a.to(torch.bfloat16) != b.to(torch.bfloat16))
        rel = ((b - a).abs() / a.abs().clamp_min(1e-30)).float().flatten()
        c = agg.setdefault(_movement_class(n), {"n": 0, "changed": 0, "changed_bf16view": 0,
                                               "tensors": 0, "dtypes": set(), "_med": []})
        c["n"] += b.numel(); c["changed"] += int(ch.sum()); c["changed_bf16view"] += int(chb.sum())
        c["tensors"] += 1; c["dtypes"].add(str(b.dtype).replace("torch.", ""))
        c["_med"].append(float(rel[torch.randint(rel.numel(), (min(rel.numel(), 200000),),
                                                device=rel.device)].median()))
    out = {"peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30, "classes": {}}
    for k, c in agg.items():
        out["classes"][k] = {"entries": c["n"], "tensors": c["tensors"],
                            "dtypes": sorted(c["dtypes"]),
                            "frac_changed": c["changed"] / max(c["n"], 1),
                            "frac_changed_bf16view": c["changed_bf16view"] / max(c["n"], 1),
                            "median_rel_change_of_tensor_medians": sorted(c["_med"])[len(c["_med"]) // 2]}
    path = os.path.join(results_dir, "movement.json")
    with open(path, "w") as f: json.dump(out, f, indent=1)
    print(f"[movement] peak {out['peak_mem_gb']:.1f} GiB; " + "; ".join(
        f"{k}: {v['frac_changed']:.1%} changed ({v['frac_changed_bf16view']:.1%} bf16-view)"
        for k, v in out["classes"].items()) + f" -> {path}")


def _save_summary(cfg, total, trainable, targeted, target_names, history,
                  n_train, n_val, total_train_nt, tokens_seen, coverage):
    path = os.path.join(cfg.results_dir, "run_summary.txt")

    best_val = min(history, key=lambda x: x["val_loss"])
    final = history[-1]

    with open(path, "w") as f:
        f.write("Fine-tuning (Attack) Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Run name:       {cfg.run_name}\n")
        f.write(f"Model:          {cfg.model_name}\n")
        f.write(f"Attack data:    {cfg.data_path}\n")
        f.write(f"Locked ckpt:    {cfg.locked_ckpt}\n")
        f.write(f"Target blocks:  {sorted(cfg.target_blocks)}\n")
        f.write(f"Train seqs:     {n_train}\n")
        f.write(f"Val seqs:       {n_val}\n")
        f.write(f"Train steps:    {cfg.train_steps}\n")
        f.write(f"LR:             {cfg.lr}\n")
        f.write(f"Seq len:        {cfg.seq_len}\n")
        f.write(f"Batch size:     {cfg.batch_size}\n")
        f.write(f"Grad accum:     {cfg.grad_accum_steps}\n")
        f.write(f"Optimizer:      {cfg.optimizer_name}\n\n")
        f.write(f"Total params:     {total:,}\n")
        f.write(f"Trainable params: {trainable:,} ({100 * trainable / total:.2f}%)\n")
        f.write(f"Targeted params:  {targeted:,}\n")
        f.write(f"Tokens seen:      {tokens_seen:,}\n")
        f.write(f"Coverage ratio:   {coverage:.4f}\n\n")
        f.write(f"Best val loss:  {best_val['val_loss']:.6f}  (step {best_val['step']})\n")
        f.write(f"Best val acc:   {max(h['val_acc'] for h in history):.6f}\n\n")
        f.write(f"Final train_loss={final['train_loss']:.6f}  val_loss={final['val_loss']:.6f}\n")

    print(f"Saved summary: {path}")


if __name__ == "__main__":
    main()
