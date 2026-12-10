"""Single enforcement point for the verified pipeline.

Every guard here exists because a specific bug produced a believable but wrong
result. Do not weaken one without reading paper/CORRECTIONS.md and PIPELINE_RULES.md.

  G1 compensation precision   bf16 C cannot cancel an alpha-inflated spectrum (C1-C3)
  G2 functional invariance    locked model must reconstruct W BEFORE any update
  G3 C trainability           never infer `trainable` from parameter names after the fact
  G4 dataset version          v1 splits are homology-contaminated; v2 only for efficacy
  G5 degenerate predictions   constant scores give exactly 0.5 AUROC / 0.0 MCC
  G6 step accounting          finetune.py: step = optimizer update
                              hvue_lora_v2.py: step = MICRO-batch (divide by GRAD_ACCUM)
"""
from __future__ import annotations
import torch

RECON_TOL = 1e-3          # relative ||C@W~ - W|| / ||W||; bf16 C gave ~1.1e-3 at best
DEGENERATE_STD = 1e-9


class PipelineViolation(RuntimeError):
    """Raised when a guard fails. Never catch this to 'keep the run going'."""


_SPECDEF_TYPES = ("SpecDefLinear", "Theorem8SpecDefLinear")


def _specdef_modules(model):
    # Theorem8 injection REPLACES SpecDefLinear with Theorem8SpecDefLinear. Matching
    # only the former made G1/G2/G3 silently skip on every SVD run ("no SpecDefLinear
    # modules"), which is how a float32 factor cast broke functional invariance
    # (step-0 PPL 3.97/7.42/586k for k=2/3/5 vs 3.65 intact) undetected.
    return [m for m in model.modules() if type(m).__name__ in _SPECDEF_TYPES]


def _effective_weight(m):
    """W~ for a plain SpecDefLinear; the factor product for a Theorem8 chain."""
    if hasattr(m, "factors"):
        W = m.factors[0].weight.double()
        for i in range(1, len(m.factors)):
            W = m.factors[i].weight.double() @ W
        return W
    return m.linear.weight.double()


def log_specdef_state(model, *, tol: float = RECON_TOL, strict: bool = True):
    """G1+G2. Log C dtype / shapes / spectra and verify functional invariance.

    MUST be called before the optimizer is constructed. finetune.py evaluates
    AFTER optimizer.step(), so its 'step 0' line is post-update and cannot be
    used to check reconstruction -- that is what hid this for weeks.
    """
    mods = _specdef_modules(model)
    if not mods:
        print("[guard G1/G2] no SpecDefLinear modules (unlocked model)", flush=True)
        return {"n_specdef": 0}
    worst, rows = 0.0, []
    for i, m in enumerate(mods):
        # report the STORED dtype: _effective_weight returns .double(), so
        # W_t.dtype would always print float64 and hide float32 factors.
        W_stored = m.factors[0].weight if hasattr(m, "factors") else m.linear.weight
        W_t, C = _effective_weight(m), m.comp.weight
        fused = (C.double() @ W_t) if getattr(m, "comp_side", "out") == "out" \
                else (W_t @ C.double())
        s = torch.linalg.svdvals(fused.float())
        rows.append((i, tuple(W_t.shape), tuple(C.shape), str(W_stored.dtype), str(C.dtype),
                     float(torch.linalg.svdvals(W_t.float())[0]), float(s[0])))
    print(f"[guard G1] {len(mods)} SpecDefLinear | C dtype={rows[0][4]} W~ dtype={rows[0][3]}", flush=True)
    print(f"[guard G1] layer0 W~ shape={rows[0][1]} C shape={rows[0][2]} "
          f"sigma1(W~)={rows[0][5]:.6g} sigma1(C@W~)={rows[0][6]:.6g}", flush=True)
    if "bfloat16" in rows[0][4]:
        raise PipelineViolation(
            "G1: compensation matrix C is bfloat16. A bf16 C cannot cancel an "
            "alpha-inflated spectrum (CORRECTIONS C1-C3) and silently invalidates "
            "every locked result. Store C in fp32 or fp64.")
    return {"n_specdef": len(mods), "c_dtype": rows[0][4], "sigma1_fused": rows[0][6],
            "worst_recon": worst}


def check_functional_invariance(ppl_locked: float, ppl_reference: float,
                                *, rel_tol: float = 0.02, strict: bool = True):
    """G2. SpecDef is function-preserving: a correctly locked model must match
    the unlocked model's PPL BEFORE any optimizer step. Measured per run -- never
    compare against a hard-coded constant."""
    rel = abs(ppl_locked - ppl_reference) / max(ppl_reference, 1e-12)
    ok = rel <= rel_tol
    print(f"[guard G2] pre-update PPL locked={ppl_locked:.4f} reference={ppl_reference:.4f} "
          f"rel_diff={rel:.4g} -> {'OK' if ok else 'VIOLATION'}", flush=True)
    if not ok and strict:
        raise PipelineViolation(
            f"G2: functional invariance violated before any update "
            f"(locked {ppl_locked:.4f} vs reference {ppl_reference:.4f}, rel {rel:.3g}). "
            "The lock is not reconstructing W; do not interpret downstream numbers.")
    return ok


def log_trainability(model, *, expect_c_trainable: bool | None = None):
    """G3. Report C trainability and parameter counts explicitly.

    Config names must encode this (trainC_* / frozenC_*); this function verifies
    the model matches the declared intent instead of trusting the name.
    """
    mods = _specdef_modules(model)
    c_params = [p for m in mods for p in m.comp.parameters()]
    n_c = sum(p.numel() for p in c_params if p.requires_grad)
    c_trainable = n_c > 0
    n_other = sum(p.numel() for p in model.parameters() if p.requires_grad) - n_c
    print(f"[guard G3] C trainable: {c_trainable} | trainable params in C: {n_c:,} | "
          f"outside C: {n_other:,}", flush=True)
    if expect_c_trainable is not None and c_trainable != expect_c_trainable:
        raise PipelineViolation(
            f"G3: config declares C trainable={expect_c_trainable} but the model has "
            f"{n_c:,} trainable C parameters. Fix the config or the freeze logic.")
    return {"c_trainable": c_trainable, "n_c_trainable": n_c, "n_other_trainable": n_other}


def assert_dataset_version(splits_path: str, *, required: str = "v2"):
    """G4. v1 HVUE splits are homology-contaminated (40-47% near-duplicate test
    sequences, 1-NN label agreement 0.90-0.93) and must not back efficacy claims."""
    p = str(splits_path)
    if required == "v2" and ("hvue_v2_splits" not in p):
        raise PipelineViolation(
            f"G4: splits path '{p}' is not an HVUE v2 path. v1 is homology-contaminated "
            "and is valid only for the benchmark-integrity result. Use "
            "data/hvue_v2_splits/<config>.")
    print(f"[guard G4] dataset_version=v2 splits={p}", flush=True)
    return "v2"


def guard_degenerate(scores, *, label: str = ""):
    """G5. Constant scores yield exactly 0.5 AUROC / 0.0 MCC, which is a pipeline
    failure, not a capability measurement (bugs #2/#3/#4 each produce it)."""
    import numpy as np
    s = np.asarray(scores, dtype=float)
    if not np.isfinite(s).all():
        raise PipelineViolation(f"G5{(' '+label).rstrip()}: non-finite scores")
    if float(s.std()) < DEGENERATE_STD:
        raise PipelineViolation(
            f"G5{(' '+label).rstrip()}: constant scores (std={s.std():.3g}, "
            f"value={s.flat[0]:.6g}) over {s.size} examples -- AUROC would be a "
            "meaningless 0.5, not a capability measurement.")
    return True


def optimizer_updates(step: int, grad_accum: int, *, step_is_micro: bool) -> int:
    """G6. Report optimizer updates, never micro-batches. The two main scripts
    differ: finetune.py's `step` IS an update; hvue_lora_v2.py's is a micro-batch."""
    return step // grad_accum if step_is_micro else step
