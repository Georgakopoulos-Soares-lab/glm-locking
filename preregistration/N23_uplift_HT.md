<!-- Verbatim copy of audit-log entry N.23. Written before any new run of the extension, per the entry's heading. -->

### N.23 Capability-uplift extension, pre-registered before any new run (2026-10-31 17:20)

Goal set by the user: establish whether unlocked fine-tuning significantly raises HT AUROC over
pretrained, with the minimum extra compute.
- At n=3: L1 unlocked - pretrained = +0.0095 AUROC clean (Welch p=0.12). That n=3 result is
  reported too.
- **Added:** L1 unlocked training seeds 45-50 (n=9 in total, seeds 42-50) and pretrained HT
  probe seeds 3-5 (n=6 in total). The configs equal `evo2_L1_unlocked_s44.yaml` except for the seed.
- **Probes:** HT only for the new seeds (BEST checkpoint, probe seed 0, same protocol).
  Pathogenicity and Transmissibility stay at their N.22 n=3.
- **Test (unchanged from N.22):** Welch, two-sided. L1 unlocked (per training seed) vs pretrained
  (per probe seed), AUROC clean primary and MCC clean secondary. Holm across the three tasks.
- **n is fixed here; no further seeds are added whatever the result.**
- **Power rationale** (assumes the n=3 SDs: training 0.0067, probe 0.0020; true gain 0.0095):
  under Holm, HT needs p < 0.0167. That gives ~80 % power at n=9 vs 6, against ~50 % at n=6.
- **Not run (judged not needed for this goal):** extra frozen-C seeds, P/T probes on the new seeds,
  the few-label probe.
