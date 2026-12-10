<!-- Verbatim excerpt of audit-log entry N.96.1: its heading and the recipe clarifications fixed before any ESM3-open run. The omitted lines report pilot run status and the software environment, not registration content. -->

### N.96.1 P1 started; P2 prepared (corpus, environment, code-path check) and two clarifications fixed before any ESM3 run (2026-11-10 10:05)

[...]

- **P2 code** scripts/esm3_pilot.py. **Clarifications, fixed now, before any ESM3 run:**
  1. LR schedule: 10% linear warm-up then CONSTANT, as the Evo recipe actually is (finetune.py lr_lambda returns 1.0
     after warm-up unless lr_schedule=cosine). N.96 said "then linear decay"; that was wrong about the Evo recipe,
     and the point was to match it.
  2. Gradient clipping at 1.0 (Evo max_grad_norm), which N.96 left unstated.
  3. Implementation detail, not a recipe change: the batch of 16 runs as 4 micro-batches of 4 with summed CE divided
     by the whole batch's masked count (gradient identical to the full-batch mean). Batch 16 in one pass ran out of
     memory (95 GiB GPU) because the first block's 256-head geometric attention keeps B x H x L x L x 3 intermediates.
