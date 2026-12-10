<!-- Verbatim copy of audit-log entry N.98. Written before any N.98 run, per the entry's heading. -->

### N.98 PRE-REGISTRATION (DEVIATION from N.96/N.97): ESM3 locking study rerun with Evo-2 sampling and genome-weighted held-out; user-approved; written BEFORE any N.98 run (2026-11-10 18:00)

User choice (reply to the N.97.8 question): "Rerun now (Recommended)". Reason: N.97.8 items 1-2 and 4.
- **Sampling (training):** draw a training GENOME uniformly, then one of its proteins with probability proportional to
  length, then the crop (<= 512 aa, uniform offset) and fresh 15% masks. This mirrors Evo-2 (genome uniform, window
  uniform within the genome, so positions are uniform within a genome). Everything else in the recipe is unchanged
  (N.96 + N.96.1 + N.97.2: AdamW fp32 states, lr 1e-5, wd 0, 10% warm-up then constant, clip 1.0, batch 16 (4 micro),
  3,000 steps, L1, best = best TRAINED monitor checkpoint).
- **Monitor (checkpoint selection):** 64 held-out proteins drawn the same way (genome uniform, then protein proportional
  to length, without repeats; seed 1234), so selection is not dominated by large DNA viruses.
- **Held-out metric (primary):** the same 9,537 proteins and fixed masks (seed 2026); score = mean over the 364 held-out
  genomes of each genome's pooled masked-token CE (sum of CE over its masked residues / its masked residue count).
  Genome bootstrap, 10,000 draws, training seeds resampled within arms; n = training seeds. The protein-weighted mean is
  reported as secondary. Pretrained and release rows are re-aggregated from their saved per-protein losses (masks are
  identical), not re-run.
- **Arms:** unlocked s42-44 and unlocked lr 1e-4 s42 (new references under the new sampling); sd_naive, sd_naive_L2,
  sd_frozenC, sd_freeze48, cf_naive, cf_canon (s42-44); sd_naive and cf_naive at lr 1e-4 (s42). 24 runs; run dirs
  results/n98_esm3_<arm>_s<seed>.
- **Rules (as N.97):** a lock holds when BEST - pretrained CI is not entirely below 0; informed attacks are equivalent
  to unlocked when the CI lies inside +-0.010 nats (fixed now: ~12% of the genome-weighted unlocked gain under the old
  recipe, -0.079, i.e. the Evo-2 proportion 0.03/0.269 = 11%); fraction of gain recovered reported.
- **Downstream:** the N.97 protocol unchanged (HVUE protein tasks, LoRA classifiers, mixed model, +-0.02 AUROC) on the
  N.98 BEST checkpoints and pretrained; queued after training, expected to run mostly on the next allocation.
- **N.97 results are kept** as a sensitivity analysis (protein-uniform sampling). The N.97 classifier runs in progress at
  the switch are stopped to free GPUs; completed ones are kept; unfinished ones are re-queued at lowest priority.
