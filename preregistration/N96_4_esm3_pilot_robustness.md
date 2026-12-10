<!-- Verbatim copy of audit-log entry N.96.4. Written before the runs it registers, per the entry's heading. -->

### N.96.4 PRE-REGISTRATION: ESM3 pilot robustness (learning rate and seed); user-approved; written BEFORE these runs (2026-11-10 12:11)

User: "yes do that" (reply to the proposal: lr 1e-4 and 3e-5, plus seeds 43-44 at 1e-5). Reason: the N.96 pilot has one
lr and one seed, so a "not viable" verdict could not separate "no gain" from "bad recipe".
- Runs (recipe exactly N.96 + N.96.1 except the stated lr / seed): results/n96_esm3_unlocked_lr1e-4_s42,
  results/n96_esm3_unlocked_lr3e-5_s42, results/n96_esm3_unlocked_s43, results/n96_esm3_unlocked_s44 (lr 1e-5).
  Each: BEST and LAST evaluations with the monitor-reproduction gate (|diff| <= 0.002 nats).
- Metric, sets, masks, decision thresholds: as N.96 (viable: CI entirely < 0 AND >= 5% masked-token perplexity
  reduction, Delta <= -0.0488 nats; marginal: CI < 0 but < 5%; not viable at that recipe: otherwise).
- How the results are read, fixed now:
  - The N.96 pilot verdict (lr 1e-5, s42, BEST) is reported first, as pre-registered.
  - Seed robustness: lr 1e-5, s42-44, BEST; Delta = mean over seeds; bootstrap resamples seeds within the arm and
    genomes across proteins (same scheme as figdata.genome_diff_p); n = 3 training seeds, never seeds x proteins.
    Same thresholds. If this verdict differs from the s42 verdict, both are reported and the difference is flagged.
  - Learning-rate robustness: each lr (1e-5 s42, 3e-5 s42, 1e-4 s42) gets its own verdict by the same rule. The
    "selected lr" is the one with the lowest best MONITOR loss (selection on the monitor, as for checkpoints, never on
    the held-out set); its held-out verdict is reported as the lr-robust verdict, alongside all three.
  - A run whose monitor loss becomes non-finite or exceeds 2x its pre-update masked-token perplexity is reported as
    unstable (its BEST checkpoint is still evaluated).
- Compute: 4 x ~50 min + 8 evaluations (~2 min each), on the idle GPUs of job 1126108 (c640-091, c640-092, c610-121,
  and others as they free up). Queue fx 743-754.
