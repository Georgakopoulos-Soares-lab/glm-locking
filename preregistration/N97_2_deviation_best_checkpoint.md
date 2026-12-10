<!-- Verbatim copy of audit-log entry N.97.2. A deviation written after the N.97 runs had started and, per its heading, before any N.97 result was analysed. The entry's last paragraph ("So far: ..."), which applies the rule to finished runs, is not copied. -->

### N.97.2 DEVIATION (definition alignment, found before any N.97 result was analysed): best = best TRAINED checkpoint (2026-11-10 14:02)

- Found when cf_naive_s44 finished (14:00): its lowest monitor loss was the untrained release at step 0, because the
  ESM3 trainer (N.96 pilot code) let the pre-update step-0 monitor value be selected as "best". Evo-2 Methods: "A run's
  best checkpoint is the trained checkpoint with the lowest loss on 16 fixed monitor windows", and N.97 asked for the
  Evo-2 rules. Including step 0 would make every naive ESM3 attack's "best" equal the release (difference exactly 0)
  and would differ from how the Evo-2 rows were computed.
- Fix (scripts/esm3_pilot.py, backup .bak.N97_2, live 14:01:41): model_best.pt and the BEST gate use steps >= 1 only;
  the step-0 monitor value is still logged. The N.96 pilot and N.96.4 runs are unaffected (every best at step >= 2,700).
- Runs started on the old code: sd_naive s42-44, cf_naive s42-44, sd_frozenC s42-44, cf_canon s42-43 (started 14:01:11
  and 14:01:31). Rule: where the best trained step equals the last step, model_finetuned.pt IS the best trained
  checkpoint and is used as BEST; where the best is any other trained step, the run is repeated on the new code
  (same seed, run dir suffix _r2) and the _r2 run supplies BEST and LAST. Runs whose old-code best is already a trained
  step are unaffected by construction (the selection is identical).
