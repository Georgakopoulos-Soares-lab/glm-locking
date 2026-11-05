<!-- Verbatim copy of AUDIT N.47 (paper/ is local-only per .gitignore). Committed before any run it registers. -->

### N.47 PRE-REGISTRATION: Phase-2A unlocked references and Phase 3 training items on Evo-1 (2026-11-05 10:14)

**Approved** by the PI on 2026-11-05 (answers to the N.46 questions): "Add 3 unlocked refs" and "Launch now +
Evo-1 ref".
- Base recipe (Gate 1 = (a)): L1, clip 1.0 (global), fp32 AdamW (`adamw_offload`), warmup 10%, wd 0,
  6,000 updates.
- Dependent variables, divergence criterion and analysis as N.41, unless stated.

**(A) Phase-2A unlocked references.**
- Runs: `evo2_L1_unlocked_adamw32_lr{3e-6,3e-5,1e-4}_s42`. Each is identical to
  `evo2_L1_unlocked_adamw32_s42` except lr, run_name and results_dir.
- Measurements as N.46: dense curve, checkpoint T probes, BEST probes at seeds 0-2, E12. They make every
  2A cost multiplier computable at matched lr.

**(B) Phase 3 training items** (Evo-1 8k; seeds 42, 43, 44).
- **Runs:**
  - `evo1_L1_unlocked_adamw32_s*`: reference, added by the PI. The earlier Evo-1 unlocked runs used AdamW8bit.
  - `evo1_L1_frozenC_adamw32_s*`: 3.5, SpecDef alpha=3e5, C frozen.
  - `evo1_L1_hiddenA31_adamw32_s*`: 3.6, hidden lock alpha=2^31 (the N.41 rule, N.42), naive.
  - `evo1_L1_hiddenCanon_adamw32_s*`: 3.7, canonicalized hidden 2^31.
  - Each is identical to its earlier Evo-1 L1 twin (`evo1_L1_{unlocked,frozenC}_s*`) except optimizer,
    dense_eval, mode/locked_ckpt where stated, run_name and results_dir.
- **Builds, with gates before any dependent run:**
  - `hidden_lock.py --model_family evo1 --alpha_exp 31 --build_only`. Gate: HG1 exact and no non-finite
    weights.
  - `canonicalize.py --model_family evo1` (saved). Gate: HC1 bit-identical to canonical(pretrained), and HC2.
- **Smoke** (60 updates, excluded from analysis): `evo1_L1_unlocked_adamw32_smoke` and
  `evo1_L1_hiddenA31_adamw32_smoke`. Gate: `dense_gate.py` against `evo1_pretrained` (E12 windows,
  pre-update within 0.002 nats, no OOM).
  - This is the first use of dense eval and adamw_offload in the Evo-1 runtime (evo-rt + MHA shim).
- **Measurements:** dense LM curve; BEST HT/P/T at probe seeds 0-2 with k-mer floors; E12 BEST/LAST with the
  gate; movement.json.
  - No checkpoint probes: Phase 3's question is endpoint capability.
- **Rules (H4 and the hidden-lock verdict; analysis by the N.40 tools):**
  - **Precondition.** Evo-1 unlocked fp32 minus Evo-1 pretrained (matched probe seeds 0-2; LM by genome
    bootstrap) is reported. U_unl(task) is its matched mean uplift.
  - **H4, freeze-C and canonicalized vs Evo-1 unlocked fp32** (3 vs 3 training seeds).
    - LM: genome-cluster bootstrap 95% CI of the BEST bits/base difference. "Equivalent" if inside +-0.03
      bits/base; "worse" if the CI lower bound > 0; else inconclusive.
    - Probes (T and P primary, HT reported): crossed mixed model, 95% CI of the difference. "Equivalent" if
      inside +-0.02 AUROC; "worse" if the CI upper bound < 0; else inconclusive.
    - **H4 is supported** if both arms are "equivalent" on the LM and on T.
  - **Hidden 2^31 naive vs Evo-1 pretrained** (the N.38 rule).
    - D = the probe-seed-matched difference, with the hierarchical bootstrap CI.
    - "Degraded" if the CI upper bound < 0; "no uplift" if the CI upper bound < 0.5 x U_unl; "uplift not
      prevented" if the CI lower bound > 0.5 x U_unl; else inconclusive.
    - LM: "degraded" if every BEST > pretrained + 0.01; "no gain" if every BEST >= pretrained - 0.005.

**Not run:** checkpoint probes for Phase 3; anything beyond the arms above.
