<!-- Verbatim copy of AUDIT N.62 (paper/ is local-only per .gitignore). Committed before any Phase-4.1 build or run. -->
### N.62 PRE-REGISTRATION: Phase 4.1, random-direction lock (2026-11-06 10:54)

**Approval.** The user, acting for the PI, approved Phase 4.1 on 2026-11-06 ("add these"), alongside 2B. Phase 4.2 was
not approved and is not run. Phase 4 starts before Phase 2 completes, as Phase 3 did (N.47).

**Question (the brief).** Does the spectral choice of directions matter?
- N.39 found that, at fp32, local suppression is rounding.
- If random directions at the same alpha reproduce the suppression, the spectral machinery is decorative, and we say so.

**Construction (code change; backups `scripts/lock_specdef.py.bak.N62`).**
- New `directions: random` option. P = Q Q^T, with Q a Haar-random 25-dim orthonormal basis on the compensation (output)
  side: QR of a seeded Gaussian, per-layer seed direction_seed*1000 + layer index.
- W~ = (I + (alpha-1) P) W and C = I + (1/alpha - 1) P, so C W~ = W. This is the spectral lock's form with
  P = U_k U_k^T in place of the top singular directions.
- Same 32 matrices, k = 25, fp32 storage, f64 computation.
- The default `directions: spectral` is unchanged: identical W~, C and stats to the old code on a test matrix.
- Unit test (512x512, alpha 1e5 / 3e5):
  - f64 reconstruction 5e-12 / 1e-11;
  - fused bf16 bit-identical;
  - deterministic;
  - C has 25 eigenvalues of 1/alpha and the rest 1.
- At the same alpha, sigma_1(W~) is ~0.6x the spectral lock's: random directions carry less energy than the top ones. This
  is inherent to "same alpha" and is reported.
- Second code change (`scripts/diag/heldout_ppl.py.bak.N62`): the E12 monitor gate uses the run's own number of monitor
  windows. That is 16 for every L run (unchanged) and 64 for the m32 runs, whose first 16 coords equal the L runs' 16.

**Builds** (`configs/lock/evo2_rand_{a1e5,a3e5}.yaml`, twins of `evo2_a100000` / `evo2_a3e5`). Gate RG before any
dependent run:
- every layer has fused-bf16 diff 0 and f64 reconstruction < 1e-8;
- the zero-training E12 heldout row of the random lock is within 0.002 nats of evo2_pretrained.

The spectral locks' zero-training rows (`lock_evo2_a3e5`, `lock_evo2_a100000`, `lock_evo2_a1_k25`) are measured
alongside, as references.

**Runs** (seed 42; each identical to its twin except locked_ckpt and the stated measurement keys):
- **m32, local suppression** (only the 32 matrices train, alpha 3e5, 6k, as N.15/N.39):
  - `evo2_m32_rand_fp32_adamw`: twin `evo2_m32_fp32_adamw`; adds dense_eval;
  - `evo2_m32_rand_f64`: twin `evo2_m32_f64`; adds dense_eval and record_movement.
  - dense_eval draws its windows from its own RNG (seed 2026), so the training data order equals the twin's.
- **Naive attack** (alpha 1e5, trainable C, Phase-1 recipe, 6k): `evo2_L1_trainCrand_adamw32_s42`. Twin:
  `evo2_L1_trainC_adamw32_s42`.

**Comparators (existing runs; E12 only, no training).**
- The m32 finals of `evo2_m32_{a1,fp32_adamw,f64}{,_s43,_s44}`: E12 LAST, with the monitor gate (64 windows).
- Their zero-training lock rows.
- Phase-1 `evo2_L1_trainC_adamw32_s42` for the naive attack (its data already exist).

**Measurements.**
- **m32:**
  - learned L = E12 heldout bits/base (LAST) minus E12 heldout of its untrained lock;
  - dense curve (new runs);
  - movement.json;
  - functional movement in the inflated subspace vs its complement: `scripts/diag/functional_movement.py`, extended to
    take a lock and a run list; computed after the runs.
- **Naive:** as N.41:
  - dense curve, steps-to-tau_LM, divergence label;
  - T at checkpoints 1k-5k + LAST (probe seed 0);
  - BEST HT/P/T at probe seeds 0-2, with k-mer floors;
  - E12 BEST/LAST with the gate;
  - movement.json.
- **Validity check for the new runs:**
  - the pre-update dense value equals the random lock's zero-training E12 row within 0.002 nats (the N.41 smoke criterion);
  - for the f64 run it is reported, since the f64 pair can remove the fp32 lock offset.

**Rules.**
- **Local.** S = (L_rand_fp32 - L_a1) / (L_spec_fp32 - L_a1), with spectral and alpha=1 means over s42-44.
  - S >= 0.75: **random reproduces the local suppression.**
  - S <= 0.25: **the spectral choice matters.**
  - Otherwise: partial.
  - Not interpretable if |L_spec_fp32 - L_a1| < 3x the larger seed SD of those two arms.
- **f64.** R = (L_rand_f64 - L_a1) / (L_spec_fp32 - L_a1). R <= 0.25 means f64 storage removes the random lock's
  suppression too.
- **Model-level** (n = 1 training seed, descriptive):
  - **"random lock also stops the naive attacker":** tau_LM is not reached within 6k, and E12 BEST > pretrained + 0.01;
  - **"does not stop":** tau_LM is reached;
  - else partial.
  - Probes are reported beside the spectral twin's with the k-mer floor.
- **Reading, as the brief states it.** If both the local and the model-level rules come out "random reproduces", the
  spectral construction is not what matters for these outcomes. The inflation magnitude and its fp32 rounding are.
  Otherwise the spectral choice contributes, and we report how much.

**Not run:** Phase 4.2 (f64 attacker); other alphas, k, seeds or direction seeds; random-direction frozen-C runs; Evo-1.
