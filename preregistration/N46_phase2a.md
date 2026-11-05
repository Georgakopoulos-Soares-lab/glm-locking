<!-- Verbatim copy of AUDIT N.46 (paper/ is local-only per .gitignore). Committed before any Phase-2A run. -->

### N.46 PRE-REGISTRATION: Phase 2A, learning-rate screen (2026-11-05 10:07)

**Basis.** Gate 1 = (a) (N.45). The brief says Phase 2 starts the day Gate 1 clears.
- Base recipe: Evo-2, L1, clip 1.0 (global), fp32 AdamW (`adamw_offload`), warmup 10%, wd 0, 6,000 updates,
  seed 42.
- Dependent variables, measurement schedule, divergence criterion and analysis are exactly those of N.41.

**Runs.** lr in {3e-6, 3e-5, 1e-4} x {SpecDef alpha=1e5 trainable C, hidden 2^32}: six new runs,
`evo2_L1_{trainC,hiddenA32}_adamw32_lr{3e-6,3e-5,1e-4}_s42`.
- Each is identical to its Phase-1 twin (`evo2_L1_{trainC,hiddenA32}_adamw32_s42`) except lr, run_name and
  results_dir.
- lr = 1e-5 is the Phase-1 run of each lock, reused.

**Per run:**
- dense LM curve;
- T probes at checkpoints 1,000 ... 5,000 and LAST (seed 0; seeds 1-2 where seed 0 crosses tau_T);
- BEST HT/P/T at probe seeds 0-2, with k-mer floors;
- E12 BEST/LAST with the gate;
- movement.json.

**Not included; asked of the PI:** unlocked references at 3e-6, 3e-5 and 1e-4. The cost multiplier is
defined against "the unlocked arm at the same lr". Without them, 2A multipliers at those lrs are not
computable; only "reached / not reached" and lower bounds relative to the 1e-5 reference can be stated.

**2A readout, for proposing 2B (the brief: 2B selection is proposed to the PI, not decided alone).**
- Per lock, rank the four lrs by dense best bits/base. "Most learning" = the lowest best bits/base.
- Proposal: take the top lr. Add the second if its best is within 0.02 bits/base of the top.
- Any 2A run reaching tau_LM or tau_T is reported at once with its step, its lr, and the Gate-2 reading
  (b) or (c).

**Smoke:** none. The code path is the Phase-1 one; only lr differs.
