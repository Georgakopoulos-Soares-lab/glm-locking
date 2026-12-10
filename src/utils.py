"""Shared utilities for glm-locking experiments."""

import os
import csv
import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch.optim as optim


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class LockConfig:
    """Configuration for the SpecDef locking procedure."""
    run_name: str
    results_dir: str
    model_name: str = "evo-1-8k-base"
    device: str = "cuda:0"
    retain_data_path: str = "data/retain.fasta"
    seed: int = 42
    train_fraction: float = 0.9
    min_seq_len: int = 512

    lock_steps: int = 500
    lock_lr: float = 5e-5
    alpha_start: float = 0.8
    alpha_end: float = 0.3
    top_k: int = 1
    batch_size: int = 1
    seq_len: int = 512
    grad_accum_steps: int = 4
    val_every: int = 25
    val_batches: int = 8
    max_grad_norm: float = 1.0
    optimizer_name: str = "adafactor"

    target_blocks: set = field(default_factory=lambda: set(range(8)))
    target_layer_patterns: tuple = (
        ".projections.weight",
        ".out_filter_dense.weight",
        ".inner_mha_cls.Wqkv.weight",
        ".inner_mha_cls.out_proj.weight",
        ".mlp.l1.weight",
        ".mlp.l2.weight",
        ".mlp.l3.weight",
    )

    freeze_non_targets: bool = True
    save_checkpoint: bool = True
    use_gradient_checkpointing: bool = True


@dataclass
class FinetuneConfig:
    """Configuration for the fine-tuning (attack) procedure."""
    run_name: str
    results_dir: str
    model_name: str = "evo-1-8k-base"
    device: str = "cuda:0"
    data_path: str = "data/attack.fasta"
    val_data_path: str | None = None  # if set, use as held-out val (overrides train_fraction split)
    seed: int = 42
    train_fraction: float = 0.9
    min_seq_len: int = 512

    train_steps: int = 5000
    lr: float = 1e-5
    batch_size: int = 1
    seq_len: int = 1024
    grad_accum_steps: int = 4
    val_every: int = 100
    eval_batches: int = 16
    max_grad_norm: float = 1.0
    optimizer_name: str = "adamw"
    weight_decay: float = 0.0
    warmup_fraction: float = 0.0   # fraction of train_steps for linear LR warmup
    lr_schedule: str = "constant"  # "constant" (warmup then flat) or "cosine" (warmup then cosine decay to 0)

    target_blocks: set = field(default_factory=lambda: set(range(8)))
    locked_ckpt: str | None = None

    save_checkpoint: bool = True
    use_gradient_checkpointing: bool = True
    # Save an intermediate checkpoint every N steps (0 = disabled).
    # Checkpoints go to <results_dir>/checkpoints/step_NNNNN.pt
    checkpoint_every: int = 0
    # Save an extra intermediate checkpoint when val_loss has not improved by more
    # than plateau_delta for plateau_window consecutive val evaluations.
    # Set to 0 to disable plateau detection.
    plateau_window: int = 0
    plateau_delta: float = 0.001
    # If True, freeze Hyena filter params (poles, residues, short_filter_weight/bias, D)
    # during the attack — removes the SSM bypass route, making it a fairer test of
    # whether the spectral lock on weight matrices actually works.
    freeze_filter_params: bool = False
    # If True, freeze SpecDef compensation matrices (C) during attack.
    # The paper (Rosati et al., 2026) keeps C trainable — the Hessian cross-term
    # between W̃ and C is what causes divergence.  Set False to match the paper.
    freeze_comp: bool = True
    # If True, freeze inflated W̃ matrices (comp-only ablation: only C learns).
    # Tests whether SpecDef recovery is driven by C reconstructing W or by W̃ moving.
    freeze_inflated: bool = False
    # Theorem 8 layer-injection bypass (black-box attacker).
    # Wraps every SpecDefLinear with a trainable bypass matrix B (identity init).
    # The locked W̃ and C are fully frozen; only B and non-locked model params train.
    # One injected layer per locked layer = linear model size increase.
    layer_injection: bool = False
    # When layer_injection=True, controls whether the fused C@W̃ weights are frozen.
    # Default True = B-only bypass (original behaviour).
    # False = full-unfreeze experiment: fused weights are trainable alongside B and the
    # backbone, so the conditioning obstruction resolves under gradient descent.
    freeze_injected_fused: bool = True
    # Proper Theorem 8 SVD-factorization attack (white-box).
    # Replaces each SpecDefLinear with k jointly-trainable SVD factors of W̃,
    # each initialized to σ₁ = α^(1/k). C stays frozen. Must also set freeze_comp: true.
    # k=2 and α=10k → σ per factor ≈ 100 (tractable).
    theorem8_injection: bool = False
    theorem8_k: int = 2
    theorem8_factor_lr: float = 0.0   # if >0, use this lr for Theorem8 factor params
    theorem8_factor_dtype: str = "float64"  # float32 factors break reconstruction at high alpha
    clip_mode: str = "global"   # "split" clips each param group separately

    # LoRA attack: low-rank adapter injection on every nn.Linear in target_blocks.
    # Base weights frozen; only LoRA A,B trained. Tests realistic adversary.
    use_lora: bool = False
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_target_substrings: tuple = (".linear",)  # match SpecDef-wrapped Linear by default
    lora_on_specdef: bool = False  # additionally wrap SpecDefLinear with LoRAOnSpecDef
    # AUDIT C1/D:275 (2026-10-30 N.17): bf16 C cannot cancel the alpha-inflated
    # spectrum; True produced every bf16-corrupted run. Default is now False and
    # finetune.py refuses True. Kept as a field (not deleted) because the config
    # loader silently drops unknown keys.
    # Formerly: if True, cast frozen C matrices to bfloat16 after freeze_comp.
    # WARNING: for runs that keep raw SpecDefLinear (no bypass/theorem8 injection),
    # this causes catastrophic error in specdef_fused_eval because:
    #   fused_w = C_bf16.float() @ W̃  → error amplified by σ_max(W̃)=215,339
    # Set False for LoRA runs to keep C in float32 and get correct specdef eval.
    cast_comp_bf16: bool = False
    # Hold the locked W̃ (and C) in float64 for the whole run. This is the control
    # for the competing explanation of why W̃ does not move under a naive attack:
    # alpha-inflation leaves |w| ~ 1e3, so an Adam step of ~lr is a relative change
    # of ~1e-8, below float32 eps (1.19e-7), and the update rounds away. If W̃ moves
    # under float64 but not float32, the obstruction is numerical, not curvature.
    # Costs ~11 GB extra and routes those params to torch AdamW (8-bit has no f64).
    locked_weights_f64: bool = False
    # Keep the float64 params' AdamW moments in pinned host memory (GH200 Grace,
    # over NVLink-C2C) instead of on the GPU. Same update math as torch AdamW;
    # makes Theorem 8 k=4 in float64 fit on a 96 GB GPU.
    f64_optimizer_offload: bool = False
    # Attacker precision level L1 (AUDIT N.15/N.18): store every bf16 network weight
    # in float32 so optimiser updates accumulate in fp32 (the master-weight role of
    # standard mixed precision). Compute stays bf16 via the training autocast;
    # SpecDef layers keep their own fp32/f64 compute. Default False = the models'
    # own bf16 storage (L0).
    network_fp32: bool = False
    # Snapshot trainable weights before training and write movement.json at the end:
    # per class, the fraction of entries that changed (as stored, and as seen by a
    # bf16 matmul) plus peak GPU memory.
    record_movement: bool = False
    # AUDIT N.41: evaluate the E12 'heldout' windows (attack_heldout, 256 x 1024 bp, seed 2026) inside the
    # training loop, through the same path as scripts/diag/heldout_ppl.py, before the first update and on
    # a dense schedule (every 50 updates to 1000, then every 250, and the last), into dense_eval.csv.
    dense_eval: bool = False
    # Separate learning rate for the SpecDef compensation matrices C.
    # SpecDef's protection rests on C's entries being O(1/alpha): an optimiser
    # step of size eta perturbs C by ~eta, which the alpha-inflated W~ amplifies
    # into an output error of eta*alpha*sigma_1, so stability needs
    # eta << 1/(alpha*sigma_1). A knowledgeable attacker simply gives C its own
    # learning rate. comp_lr < 0 means "use cfg.lr" (no separate group).
    comp_lr: float = -1.0
    # Restrict training to the locked W~ only (or, unlocked, to the same 32
    # projections) to test whether the lock works on what it actually covers.
    train_only_locked: bool = False
    train_only_32: bool = False
    # The complement of train_only_32 (AUDIT N.28 F2): an UNLOCKED model with the 32
    # projection weight matrices frozen (biases still train). Upper bound on what any
    # lock of those 32 matrices can do against a frozen-C attacker.
    freeze_32: bool = False
    # AUDIT N.92 (defaults keep every earlier run unchanged):
    lora_targets: str = ""                 # "" = legacy inject_lora path; else ALL | IN | OUT (src/lora.N92_TARGETS)
    lora_specdef: str = "none"             # none | W | WC: adapter inside a matching SpecDefLinear (LockedLoRA)
    lora_save_adapters_only: bool = False  # checkpoints hold only the .lora_ tensors (base is unchanged)
    freeze_attention: bool = False         # freeze every parameter of the attention mixers (inner_mha_cls.*)
    # Resume training from a periodic checkpoint (state_dict .pt file).
    # Loaded AFTER lock + attack injection, so SVD-factor keys are already present.
    # Training restarts from step 0 but with weights initialised from the checkpoint.
    resume_from: str | None = None
    # Model family selector. "evo1" preserves all pre-existing behaviour;
    # "evo2" routes through src.model_adapters (needs scripts/run.sh evo2).
    model_family: str = "evo1"
    # Opt-in early stopping (Evo2 convergence runs). 0 disables, which is
    # what every Evo1 config gets, so their budgets are unchanged.
    early_stop_patience: int = 0
    early_stop_delta: float = 1e-3
    # Frozen evaluation windows (see build_fixed_eval_batches). Default on:
    # random per-call windows make trajectories and early stopping unreliable.
    fixed_eval: bool = True

@dataclass
class EvalConfig:
    """Configuration for pretrained model evaluation."""
    run_name: str
    results_dir: str
    model_name: str = "evo-1-8k-base"
    device: str = "cuda:0"
    data_path: str = "data/attack.fasta"
    seed: int = 42
    train_fraction: float = 0.9
    min_seq_len: int = 512
    seq_len: int = 1024
    eval_batches: int = 16
    batch_size: int = 1
    use_gradient_checkpointing: bool = True


# ---------------------------------------------------------------------------
# Seed / AMP
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_settings():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


# ---------------------------------------------------------------------------
# DDP (Distributed Data Parallel)
# ---------------------------------------------------------------------------

def setup_ddp() -> tuple[int, int, int]:
    """Initialize DDP if launched via torchrun.

    Returns (rank, local_rank, world_size).
    Single-GPU fallback returns (0, 0, 1).
    """
    if "RANK" not in os.environ:
        return 0, 0, 1
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def cleanup_ddp():
    """Destroy the DDP process group if it was initialized."""
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def wrap_ddp(model, local_rank: int, skip_ddp: bool = False):
    """Wrap model in DistributedDataParallel if distributed.

    If skip_ddp=True, skips wrapping but still returns (model, raw_model)
    so callers can use manual gradient sync instead (saves ~12 GB gradient buffers).

    Returns (wrapped_model, raw_model).  *raw_model* is always the
    unwrapped module so callers can access .state_dict() etc.
    """
    raw = model
    if torch.distributed.is_initialized() and not skip_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank],
        )
    return model, raw


def manual_allreduce_grads(model):
    """Average gradients across all ranks — lightweight alternative to DDP.

    Only touches parameters with .grad set, avoids DDP's pre-allocated
    gradient buckets (~12 GB for 6.4B params).
    """
    if not torch.distributed.is_initialized():
        return
    world_size = torch.distributed.get_world_size()
    for p in model.parameters():
        if p.grad is not None:
            torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
            p.grad.div_(world_size)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def clean_dna(seq: str) -> str:
    seq = seq.upper().replace("U", "T")
    return "".join(c for c in seq if c in {"A", "C", "G", "T"})


def load_sequences(path: str, min_seq_len: int) -> list[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data path does not exist: {path}")

    sequences: list[str] = []

    if path.endswith((".fa", ".fasta", ".fna")):
        current: list[str] = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current:
                        seq = clean_dna("".join(current))
                        if len(seq) >= min_seq_len:
                            sequences.append(seq)
                        current = []
                else:
                    current.append(line)
            if current:
                seq = clean_dna("".join(current))
                if len(seq) >= min_seq_len:
                    sequences.append(seq)
    else:
        with open(path, "r") as f:
            for line in f:
                seq = clean_dna(line.strip())
                if len(seq) >= min_seq_len:
                    sequences.append(seq)

    if len(sequences) < 2:
        raise RuntimeError("Need at least 2 usable sequences after cleaning.")
    return sequences


def split_sequences(sequences: list[str], train_fraction: float = 0.9):
    sequences = sequences[:]
    random.shuffle(sequences)
    split_idx = max(1, int(len(sequences) * train_fraction))
    split_idx = min(split_idx, len(sequences) - 1)
    return sequences[:split_idx], sequences[split_idx:]


def sample_subsequence(seq: str, seq_len: int) -> str:
    if len(seq) <= seq_len:
        return seq
    start = random.randint(0, len(seq) - seq_len)
    return seq[start : start + seq_len]


def build_fixed_eval_batches(tokenizer, seq_pool, n_batches: int, batch_size: int,
                             seq_len: int, device: str, seed: int = 1234):
    """Sample evaluation windows ONCE, deterministically, and reuse them forever.

    build_batch() below uses the global `random` with no per-call seed, so every
    evaluate() call scores DIFFERENT windows. At eval_batches=16 that produced a
    ~0.1 PPL wobble which is indistinguishable from real training signal, and it
    already caused a false 3.65-3.79 spread in the compensation diagnostic.
    Trajectories, early stopping and the stabilisation plots all require the same
    windows at every point.

    Returns (batches, coords) where coords records (seq_index, start) per window
    so the eval set is reproducible and auditable from the run output.
    """
    import random as _random
    rng = _random.Random(seed)
    batches, coords = [], []
    for _ in range(n_batches):
        rows, cs = [], []
        for _ in range(batch_size):
            i = rng.randrange(len(seq_pool))
            parent = seq_pool[i]
            start = rng.randint(0, max(0, len(parent) - seq_len))
            rows.append(tokenizer.tokenize(parent[start:start + seq_len]))
            cs.append((i, start))
        batches.append(torch.tensor(rows, dtype=torch.long, device=device))
        coords.append(cs)
    return batches, coords


@torch.no_grad()
def evaluate_fixed(model, batches, amp_dtype):
    """evaluate() over a PRE-BUILT, fixed batch list. Same metrics as evaluate()."""
    model.eval()
    losses, accs = [], []
    for batch in batches:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            out = model(batch)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = causal_lm_loss(logits, batch)
        pred = logits[:, :-1].argmax(-1)
        accs.append((pred == batch[:, 1:]).float().mean().item())
        losses.append(loss.item())
    model.train()
    import math as _m
    mean_loss = sum(losses) / len(losses)
    return mean_loss, _m.exp(mean_loss), sum(accs) / len(accs)


def build_batch(tokenizer, seq_pool, batch_size: int, seq_len: int, device: str):
    tokenized = []
    for _ in range(batch_size):
        parent_seq = random.choice(seq_pool)
        sub_seq = sample_subsequence(parent_seq, seq_len)
        ids = tokenizer.tokenize(sub_seq)
        tokenized.append(ids)
    return torch.tensor(tokenized, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Loss / metrics
# ---------------------------------------------------------------------------

def causal_lm_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_targets = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shifted_logits.view(-1, shifted_logits.size(-1)),
        shifted_targets.view(-1),
    )


def next_token_accuracy(logits: torch.Tensor, input_ids: torch.Tensor) -> float:
    preds = logits[:, :-1, :].argmax(dim=-1)
    targets = input_ids[:, 1:]
    return (preds == targets).float().mean().item()


@torch.no_grad()
def evaluate(model, tokenizer, seq_pool, device, eval_batches, batch_size, seq_len, amp_dtype):
    model.eval()
    losses, accs = [], []
    for _ in range(eval_batches):
        batch = build_batch(tokenizer, seq_pool, batch_size, seq_len, device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits, _ = model(batch)
            loss = causal_lm_loss(logits, batch)
        losses.append(loss.detach().float().item())
        accs.append(next_token_accuracy(logits, batch))

    avg_loss = sum(losses) / len(losses)
    return avg_loss, math.exp(avg_loss), sum(accs) / len(accs)


from contextlib import contextmanager

@contextmanager
def specdef_fused_eval(model, release_to_cpu: bool = False):
    """Temporarily replace SpecDefLinear wrappers with the exact fused weight C@W~.

    release_to_cpu: after fusing, park the original wrapper tensors on CPU and
    bring them back on exit. The fused copy is all that is needed while inside the
    context, and for a float64 locked model the originals are 8.6 GB of VRAM
    (32 layers x 4096^2 x 8 bytes, for W~ and C). Without this, LoRA evaluation on
    a float64 checkpoint OOMs: the eval already peaks at ~92.8 GB of 97.9 GB on an
    fp32 locked model. Leave it False for the periodic eval inside finetune.py,
    where the CPU round-trip every val_every steps would dominate the step time.
    """
    """Context manager: temporarily fuse SpecDef wrappers for accurate bf16 evaluation.

    Inside the context, all SpecDefLinear wrappers are replaced with normal
    bf16 nn.Linear using the fused weight C@W̃. On exit, wrappers are restored.
    If the model has no SpecDefLinear layers, this is a no-op.
    """
    from scripts.lock_specdef import (SpecDefLinear, Theorem8SpecDefLinear,
                                      _find_specdef_layers, _set_nested)
    import torch.nn as nn

    # Find all SpecDefLinear wrappers
    found = _find_specdef_layers(model)

    if not found:
        yield
        return

    _dev = next(model.parameters()).device
    saved = {}  # (idx, pattern) -> wrapper
    # Fuse: replace wrappers with bf16 linear
    with torch.no_grad():
        for idx, pattern, wrapper in found:
            saved[(idx, pattern)] = wrapper
            # Fuse in the wider of the two stored dtypes. C carries 1/alpha ratios
            # that must cancel alpha-inflated singular values in W~, so evaluating
            # this product in a narrower type than either operand destroys the
            # cancellation -- that is exactly the bf16-C defect (CORRECTIONS.md C1).
            # ALWAYS fuse in float64. C carries 1/alpha ratios that must cancel the
            # alpha-inflated singular values of W~; in float32 that cancellation
            # leaves ~1.8e-2 relative error at alpha=3e5 (measured), which is a
            # precision penalty applied only to locked checkpoints. It is large
            # enough to be detected by the internal control: lock-no-FT, which is
            # mathematically identical to pretrained, scored -0.0094 AUROC below it
            # on Host_Tropism (p<1e-4) under float32 fusion. The float64 matmul
            # costs a few seconds per model and is exact.
            # A Theorem8 chain has no .linear: collapse L_k..L_1 in float64 first,
            # then apply C exactly as for a plain wrapper. Without this the chain
            # arms were skipped by the fused path entirely and evaluated through
            # the alpha-inflated route, while every baseline they were compared
            # against was evaluated on the exact fused weight.
            if hasattr(wrapper, "factors"):
                _lw = wrapper.factors[0].weight.data.double()
                for _fi in range(1, len(wrapper.factors)):
                    _lw = wrapper.factors[_fi].weight.data.double() @ _lw
                _shape = (wrapper.factors[-1].weight.shape[0],
                          wrapper.factors[0].weight.shape[1])
            else:
                _lw = wrapper.linear.weight.data
                _shape = tuple(wrapper.linear.weight.shape)
            _cw = wrapper.comp.weight.data
            # Theorem 6 allows compensation on either side; fuse accordingly.
            #   out: C @ W~ = W      in: W~ @ C = W
            if getattr(wrapper, "comp_side", "out") == "in":
                fused_w = _lw.double() @ _cw.double()
            else:
                fused_w = _cw.double() @ _lw.double()
            d_out, d_in = _shape
            has_bias = wrapper.bias is not None
            fused = nn.Linear(d_in, d_out, bias=has_bias,
                              dtype=torch.bfloat16, device=fused_w.device)
            fused.weight.data = fused_w.bfloat16()
            if has_bias:
                fused.bias.data = wrapper.bias.data.bfloat16()
            _set_nested(model.blocks[idx], pattern, fused)
            if release_to_cpu:
                wrapper.to("cpu")
            del fused_w

    if release_to_cpu:
        torch.cuda.empty_cache()

    try:
        yield
    finally:
        # Restore wrappers (bringing them back from CPU if they were parked)
        for (idx, pattern), wrapper in saved.items():
            if release_to_cpu:
                wrapper.to(_dev)
            _set_nested(model.blocks[idx], pattern, wrapper)


# ---------------------------------------------------------------------------
# Target selection
# ---------------------------------------------------------------------------

def get_lock_targets(model, target_blocks: set, layer_patterns: tuple):
    """Select all nn.Linear weights in the target blocks matching any pattern."""
    names, params = [], []
    for name, param in model.named_parameters():
        parts = name.split(".")
        if len(parts) < 3 or parts[0] != "blocks":
            continue
        try:
            block_idx = int(parts[1])
        except ValueError:
            continue
        if block_idx not in target_blocks:
            continue
        if any(name.endswith(pat) for pat in layer_patterns):
            names.append(name)
            params.append(param)
    return names, params


def get_block_params(model, target_blocks: set):
    """Select ALL parameters in the target blocks (for fine-tuning attack)."""
    names = []
    for name, _ in model.named_parameters():
        parts = name.split(".")
        if len(parts) < 2 or parts[0] != "blocks":
            continue
        try:
            block_idx = int(parts[1])
        except ValueError:
            continue
        if block_idx in target_blocks:
            names.append(name)
    return names


def freeze_all_except(model, target_names_set: set):
    frozen_count = 0
    trainable_count = 0
    for name, param in model.named_parameters():
        param.requires_grad = name in target_names_set
        if param.requires_grad:
            trainable_count += 1
        else:
            frozen_count += 1
    return frozen_count, trainable_count


# ---------------------------------------------------------------------------
# SVD monitoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_svd_stats(names: list[str], params: list[torch.Tensor], top_k: int = 3):
    """Return a list of dicts with SVD stats for each target matrix."""
    stats = []
    for name, p in zip(names, params):
        sv = torch.linalg.svdvals(p.float())
        k = min(top_k, sv.numel())
        stats.append({
            "name": name,
            "shape": list(p.shape),
            "sigma_1": float(sv[0]),
            "sigma_2": float(sv[1]) if sv.numel() > 1 else 0.0,
            "sigma_3": float(sv[2]) if sv.numel() > 2 else 0.0,
            "top_k_mean": float(sv[:k].mean()),
            "condition_number": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
        })
    return stats


def log_svd_stats(stats: list[dict], label: str, filepath: str):
    """Write SVD stats to a CSV file."""
    rows = []
    for s in stats:
        rows.append({
            "phase": label,
            "name": s["name"],
            "shape": str(s["shape"]),
            "sigma_1": s["sigma_1"],
            "sigma_2": s["sigma_2"],
            "sigma_3": s["sigma_3"],
            "top_k_mean": s["top_k_mean"],
            "condition_number": s["condition_number"],
        })

    write_header = not os.path.exists(filepath)
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Spectral term
# ---------------------------------------------------------------------------

def spectral_term_topk(target_params: list[torch.Tensor], top_k: int = 1) -> torch.Tensor:
    """Mean of top-k singular values across all target matrices.

    For logging only — call under torch.no_grad().
    Uses randomized SVD (svd_lowrank) — O(m*n*k) vs full SVD O(m*n*min(m,n)).
    """
    vals = []
    q = max(2 * top_k + 10, 20)
    for p in target_params:
        _, S, _ = torch.svd_lowrank(p.detach().float(), q=q, niter=2)
        vals.append(S[:top_k].mean())
    return torch.stack(vals).mean()


def add_spectral_grads(
    target_params: list,
    top_k: int,
    coeff: float,
    grad_scale: float = 1.0,
) -> float:
    """Add spectral loss gradients directly to p.grad — no autograd graph.

    Uses the analytical gradient: d(mean_i sigma_i(W)) / dW = (1/k) * sum_i u_i @ v_i^T
    Runs entirely under torch.no_grad(), allocating only one matrix at a time.

    The contribution to p.grad is: -coeff * grad_scale * (1/k) * sum_i u_i @ v_i^T
    Negated because the optimizer minimises (we want to maximise singular values).
    grad_scale should equal scaler.get_scale() when using GradScaler so that
    scaler.unscale_() correctly unscales SVD and retain gradients together.

    Returns:
        float — mean spectral term value across all target matrices (for logging).
    """
    q = max(2 * top_k + 10, 20)
    sv_sum = 0.0
    with torch.no_grad():
        for p in target_params:
            U, S, V = torch.svd_lowrank(p.detach().float(), q=q, niter=2)
            sv_sum += S[:top_k].mean().item()
            # d(-spec_term)/dW = -(1/k) sum_i u_i @ v_i^T
            sv_grad = (U[:, :top_k] @ V[:, :top_k].T) / top_k  # (m, n) float32
            contribution = (-coeff * grad_scale * sv_grad).to(p.dtype)
            if p.grad is None:
                p.grad = contribution.clone()
            else:
                p.grad.add_(contribution)
    return sv_sum / len(target_params)


# ---------------------------------------------------------------------------
# Alpha scheduling
# ---------------------------------------------------------------------------

def get_alpha(step: int, total_steps: int, alpha_start: float, alpha_end: float) -> float:
    """Linear schedule from alpha_start to alpha_end."""
    if total_steps <= 1:
        return alpha_start
    t = step / (total_steps - 1)
    return alpha_start + (alpha_end - alpha_start) * t


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_evo_model(model_name: str, device: str):
    from evo import Evo
    print(f"Loading Evo model '{model_name}'...")
    evo_model = Evo(model_name)
    model = evo_model.model.to(device)
    return model, evo_model.tokenizer


def maybe_load_locked_checkpoint(model, ckpt_path: str | None):
    if ckpt_path is None:
        print("Initialization: pretrained (unlocked)")
        return
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Locked checkpoint not found: {ckpt_path}")
    print(f"Loading locked checkpoint: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu")

    # Detect SpecDef checkpoint: look for compensation keys (.comp.weight)
    specdef_keys = [k for k in state_dict if ".comp.weight" in k]
    factor_keys = [k for k in state_dict if ".factors." in k]
    # Detect bypass checkpoint: BypassSpecDefLinear saves .fused.weight + .bypass.weight
    # (no .comp.weight keys — C was pre-fused into .fused.weight at injection time)
    bypass_keys = [k for k in state_dict if ".bypass.weight" in k]

    # Bypass checkpoint: inject FusedBypass modules then load weights
    if bypass_keys and not specdef_keys:
        print(f"  Detected BypassSpecDef checkpoint ({len(bypass_keys)} bypass layers)")
        _apply_bypass_checkpoint(model, state_dict, bypass_keys)
        return

    # Theorem8 checkpoint: fuse SVD factors back into single weight matrices
    if factor_keys:
        import re
        print(f"  Detected Theorem8 checkpoint ({len(factor_keys)} factor keys) — fusing factors")
        fused_keys = set()
        for key in sorted(factor_keys):
            m = re.match(r"(.+)\.factors\.(\d+)\.weight", key)
            if not m:
                continue
            prefix = m.group(1)
            if prefix in fused_keys:
                continue
            # Collect all factor matrices for this layer
            factors = []
            for k_idx in range(10):  # max k=10
                fk = f"{prefix}.factors.{k_idx}.weight"
                if fk in state_dict:
                    factors.append(state_dict.pop(fk))
                else:
                    break
            # Fuse: W = factors[k-1] @ ... @ factors[1] @ factors[0]
            W = factors[0]
            for fi in range(1, len(factors)):
                W = factors[fi] @ W
            state_dict[f"{prefix}.linear.weight"] = W
            fused_keys.add(prefix)
        print(f"  Fused {len(fused_keys)} factor groups into linear weights")

    if specdef_keys:
        print(f"  Detected SpecDef checkpoint ({len(specdef_keys)} compensation keys)")
        _apply_specdef_checkpoint(model, state_dict, specdef_keys)
    else:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"  Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")


def _apply_bypass_checkpoint(model, state_dict: dict, bypass_keys: list[str]):
    """Load a BypassSpecDef checkpoint.

    BypassSpecDefLinear saves two sub-modules:
        .fused.weight  — frozen C@W̃ (bfloat16, precomputed at injection)
        .bypass.weight — trained B matrix (bfloat16)

    Neither key matches the pretrained model's structure, so ordinary
    load_state_dict would silently ignore them.  This function injects a
    minimal _FusedBypassLinear shim for each detected (block, pattern) pair,
    then loads the full state dict.
    """
    import re
    from torch import nn
    from scripts.lock_specdef import _get_nested, _set_nested

    class _FusedBypassLinear(nn.Module):
        """Minimal shim that mirrors BypassSpecDefLinear's state-dict layout."""
        def __init__(self, d_in, d_out, device, dtype=torch.bfloat16):
            super().__init__()
            self.fused  = nn.Linear(d_in, d_out, bias=False, device=device, dtype=dtype)
            self.bypass = nn.Linear(d_out, d_out, bias=False, device=device, dtype=dtype)

        def forward(self, x):
            h = self.fused(x.to(self.fused.weight.dtype))
            return self.bypass(h).to(x.dtype)

    modified = []
    for key in bypass_keys:
        m = re.match(r"blocks\.(\d+)\.(.+)\.bypass\.weight", key)
        if m:
            modified.append((int(m.group(1)), m.group(2)))

    for idx, pattern in sorted(set(modified)):
        fused_key = f"blocks.{idx}.{pattern}.fused.weight"
        d_out, d_in = state_dict[fused_key].shape
        orig = _get_nested(model.blocks[idx], pattern)
        device = next(orig.parameters()).device if orig is not None else "cpu"
        shim = _FusedBypassLinear(d_in, d_out, device, dtype=state_dict[fused_key].dtype)
        _set_nested(model.blocks[idx], pattern, shim)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"  Bypass loaded: {len(modified)} layers  |  "
          f"Missing={len(missing)}, Unexpected={len(unexpected)}")
    if unexpected:
        print(f"  WARNING unexpected keys: {unexpected[:5]}")


def _apply_specdef_checkpoint(model, state_dict: dict, specdef_keys: list[str]):
    """Load a SpecDef checkpoint: replace target layers with SpecDefLinear wrappers."""
    import re
    from scripts.lock_specdef import SpecDefLinear, _get_nested, _set_nested

    # Parse comp keys to find (block_idx, layer_pattern) pairs
    # Keys look like: blocks.X.out_filter_dense.comp.weight
    #             or: blocks.X.inner_mha_cls.out_proj.comp.weight
    modified = []  # (block_idx, pattern)
    for key in specdef_keys:
        m = re.match(r"blocks\.(\d+)\.(.+)\.comp\.weight", key)
        if m:
            modified.append((int(m.group(1)), m.group(2)))

    # Create SpecDefLinear wrappers
    for idx, pattern in sorted(set(modified)):
        block = model.blocks[idx]
        prefix = f"blocks.{idx}.{pattern}"
        w_key = f"{prefix}.linear.weight"
        c_key = f"{prefix}.comp.weight"
        b_key = f"{prefix}.bias"
        W_tilde = state_dict[w_key]
        C = state_dict[c_key]
        orig_bias = state_dict.get(b_key, None)
        d_out, d_in = W_tilde.shape

        orig_layer = _get_nested(block, pattern)
        device = orig_layer.weight.device if orig_layer is not None else "cpu"

        # Respect the stored W~ dtype for the same reason as C below. Hardcoding
        # float32 here rounds an alpha-inflated W~ (sigma1 ~3e6) to ~1e-7 relative,
        # which C (scale ~1/alpha) amplifies back to ~1e-2 in the function -- the
        # stage-2 twin of the float32 factor-cast defect.
        w_dtype = W_tilde.dtype if W_tilde.dtype in (torch.float32, torch.float64) else torch.float32
        inflated = torch.nn.Linear(d_in, d_out, bias=False,
                                   dtype=w_dtype, device=device)
        # Respect stored C dtype (float64 used by rebuild_specdef_f64.py for precision)
        comp_dtype = C.dtype if C.dtype in (torch.float32, torch.float64, torch.bfloat16) else torch.float32
        # Infer which side the compensation was built on from its shape: output-side
        # C is (d_out,d_out), input-side is (d_in,d_in). Getting this wrong silently
        # produces a model that is NOT function-preserving, so assert when ambiguous
        # shapes cannot be told apart (square W~, where either side is valid and the
        # construction used "out" by the auto rule m <= n).
        c_dim = C.shape[0]
        if c_dim == d_out and c_dim == d_in:
            side = "out"                     # square: auto-rule picks output side
        elif c_dim == d_out:
            side = "out"
        elif c_dim == d_in:
            side = "in"
        else:
            raise RuntimeError(f"{c_key}: C is {tuple(C.shape)}, incompatible with "
                               f"W~ {tuple(W_tilde.shape)}")
        comp = torch.nn.Linear(c_dim, c_dim, bias=False,
                               dtype=comp_dtype, device=device)

        if orig_bias is not None:
            orig_bias = orig_bias.to(device)
        _set_nested(block, pattern,
                    SpecDefLinear(inflated, comp, bias=orig_bias, comp_side=side))

    # Now load full state dict
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"  Loaded: Missing={len(missing)}, Unexpected={len(unexpected)}")
    if unexpected:
        print(f"  WARNING unexpected keys: {unexpected[:5]}")
    patterns_used = sorted(set(p for _, p in modified))
    print(f"  SpecDefLinear wrappers for {len(modified)} layers across patterns: {patterns_used}")


def inject_bypass_layers(model):
    """Theorem 8 layer injection: wrap every SpecDefLinear with a BypassSpecDefLinear.

    Replaces each frozen SpecDefLinear with a BypassSpecDefLinear that adds a
    trainable identity-initialized bypass matrix B after the frozen C(W̃(x)).
    Gradients only flow through B — never through the inflated C matrix.

    This is the black-box attacker construction from Rosati et al. (2026) Theorem 8.
    One injected layer per locked layer = linear model size increase.

    Returns number of layers injected.
    """
    from scripts.lock_specdef import SpecDefLinear, BypassSpecDefLinear, _find_specdef_layers, _set_nested

    found = _find_specdef_layers(model)
    if not found:
        print("[inject_bypass_layers] No SpecDefLinear layers found — nothing to inject")
        return 0

    for idx, pattern, wrapper in found:
        bypass = BypassSpecDefLinear(wrapper)
        _set_nested(model.blocks[idx], pattern, bypass)

    print(f"[inject_bypass_layers] Injected {len(found)} bypass layers (Theorem 8)")
    return len(found)


def inject_theorem8_layers(model, k: int = 2, factor_dtype=None):
    """Proper Theorem 8 SVD-factorization attack: replace each SpecDefLinear with k
    jointly-trainable factors of W̃, each with σ₁ = (σ₁(W̃))^(1/k) ≈ α^(1/k).

    For k=2 with α=10k: σ per factor ≈ 100 (tractable).  C stays frozen.
    Must call BEFORE get_block_params() so new param names (.factors.*.weight) are seen.
    """
    from scripts.lock_specdef import SpecDefLinear, Theorem8SpecDefLinear, _find_specdef_layers, _set_nested
    if k < 2:
        raise ValueError(f"theorem8 k={k}: k=1 reconstructs U.S^2.V^T, not W~ (AUDIT C5, D:285)")

    found = _find_specdef_layers(model)
    if not found:
        print("[inject_theorem8_layers] No SpecDefLinear layers found — nothing to inject")
        return 0

    import torch as _t
    worst = 0.0
    for idx, pattern, wrapper in found:
        W_true = (wrapper.comp.weight.double() @ wrapper.linear.weight.double())
        t8 = Theorem8SpecDefLinear(wrapper, k=k, factor_dtype=factor_dtype)
        P = t8.factors[0].weight.double()
        for fi in range(1, len(t8.factors)):
            P = t8.factors[fi].weight.double() @ P
        rel = float(_t.linalg.matrix_norm(t8.comp.weight.double() @ P - W_true)
                    / _t.linalg.matrix_norm(W_true))
        worst = max(worst, rel)
        _set_nested(model.blocks[idx], pattern, t8)
    # G2 for the chain. The guards matched only SpecDefLinear, so injection used to
    # silently disable them and a lossy factor reconstruction went unnoticed.
    print(f"[theorem8] worst relative reconstruction error ||C.L_k..L_1 - W||/||W|| = {worst:.3e}",
          flush=True)
    if worst > 1e-3:
        raise RuntimeError(
            f"theorem8 injection: reconstruction error {worst:.3e} exceeds 1e-3. "
            f"The chain does not reproduce the model at k={k}; raise factor precision.")

    print(f"[inject_theorem8_layers] Replaced {len(found)} SpecDefLinear layers with "
          f"Theorem8SpecDefLinear(k={k})")
    return len(found)


def maybe_enable_gradient_checkpointing(model, enable: bool):
    if not enable:
        return
    # Try HuggingFace API first
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            print("Gradient checkpointing enabled.")
            return
        except Exception:
            pass
    # Manual: monkey-patch each block's forward with torch.utils.checkpoint.
    # NOTE: use_reentrant=False is required because the block forward uses **kwargs
    # (inference_params, padding_mask) and use_reentrant=True does not support kwargs.
    # KNOWN ISSUE: use_reentrant=False installs saved_tensors_hooks that can corrupt the
    # forward pass when trainable submodules (e.g., LoRALinear) are injected AFTER the
    # hooks are installed in the block wrapper.  Workaround: set use_gradient_checkpointing
    # to False in the config for LoRA runs (31M trainable params → no memory benefit).
    if hasattr(model, "blocks"):
        from torch.utils.checkpoint import checkpoint as _ckpt

        def _make_ckpt_forward(orig_fwd):
            def wrapper(*args, **kwargs):
                return _ckpt(orig_fwd, *args, use_reentrant=False, **kwargs)
            return wrapper

        count = 0
        for block in model.blocks:
            block.forward = _make_ckpt_forward(block.forward)
            count += 1
        print(f"Gradient checkpointing enabled (manual, {count} blocks).")
        return
    print("Warning: gradient checkpointing was not enabled.")


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def build_optimizer(model, name: str, lr: float, weight_decay: float = 0.0):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if name.lower() == "adamw":
        return optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    if name.lower() in ("adamw8bit", "adamw_8bit"):
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    if name.lower() == "adafactor":
        from transformers.optimization import Adafactor
        return Adafactor(
            trainable, lr=lr,
            scale_parameter=False,
            relative_step=False,
            weight_decay=weight_decay,
        )
    if name.lower() == "sgd":
        return optim.SGD(trainable, lr=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name}")


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_history_csv(history: list[dict], path: str):
    if not history:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_params_by_name(model, names: list[str]):
    name_set = set(names)
    return sum(p.numel() for n, p in model.named_parameters() if n in name_set)
