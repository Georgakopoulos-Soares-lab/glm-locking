<!-- Verbatim copy of audit-log entry N.22. Written before any L1/L2 or wd0 Pathogenicity/Transmissibility probe existed, per the entry. -->

### N.22 Pathogenicity and Transmissibility added, pre-registered before any result (2026-10-31 16:55)

The user asked to test the other two HVUE tasks. This reverses two earlier decisions, both
disclosed here:
- Pathogenicity had been left out at the user's request. Its N.9 uplift did not survive a 6th
  probe seed or test-set cleaning (N.11).
- Transmissibility was excluded for probe instability (N.9).

Fixed now, before any L1/L2 or wd0 P/T probe exists:
- **Split, probe and checkpoint:** HVUE v2 hard_capped_1000bp (the canonical split for these
  tasks); the `cfg/e2_probe.sh` protocol, identical to HT; probe seed 0; BEST checkpoint.
- **Order:** the 15 L1/L2 runs (seed-major), then the 12 default-setting wd0 runs
  (unlocked, frozen C, trainable C, Theorem 8 k=2; s42-44).
- **Metrics:** AUROC and MCC on the allclean mask are primary (Pathogenicity 991/1792,
  Transmissibility 1606/2497 test rows); the full test set is secondary.
- **Reference:** pretrained, probe seeds 0-5 (existing).
- **Rules:** the N.18 rules, per task. The capability-uplift test (L1 unlocked vs pretrained)
  is Holm-corrected across the three tasks.
- **Reporting:** all three tasks are reported whatever the outcome. No task is dropped or
  promoted after seeing results.
- **Probe-fit failure rule (N.7):** a probe is flagged if its dev AUROC is more than 0.10 below
  the median dev AUROC of all probes of that task. Results are reported with and without
  flagged fits.

N.22 clarification (2026-10-31 16:55). The pre-registered probe-fit failure cut also flags
the trainable-C runs stuck on the near-uniform plateau: HT L0 trainC s44, L0 theorem8_k2 s44,
L2 trainC s42 and s44. Their dev AUROC is low because the model is damaged, not because the
LoRA fit failed. The rule is unchanged, and both tables are reported as fixed. The "excluding
flagged" table removes real damage for trainable C and must not be read as cleaner evidence.
Report: `scripts/diag/report_downstream.py` -> `results/downstream_report.md`.
