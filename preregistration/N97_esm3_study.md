<!-- Verbatim copy of audit-log entry N.97. Written before any run of the study, per the entry's heading. -->

### N.97 PRE-REGISTRATION: ESM3-open locking study mirroring the Evo-2 grid (one strength per lock), with downstream tasks; written BEFORE any run (2026-11-10 13:15)

User request: "do the esm lockign study as in evo2 for one lock value a good one big one and the lock result analysis
with doetstrema tasks as in evo2 to have a coherent story". Interpretation (flagged): both locks, each at its Evo-2
headline strength, every Evo-2 outcome-table row that has an ESM3 analogue, and the same downstream protocol.

**Model, recipe, metric.** ESM3-open (esm3-sm-open-v1, 48 blocks, d = 1,536), sequence track only, precision L1
(fp32 weights, bf16 autocast, locked pair fp32 with autocast off inside the pair). Recipe = the N.96 pilot recipe,
which matches the Evo token budget: AdamW fp32 states, lr 1e-5, wd 0, 10% warm-up then constant, clip 1.0, batch 16
crops <= 512 aa (4 micro-batches), 3,000 steps, monitor (64 held-out proteins) every 100 steps, best checkpoint =
lowest monitor loss. Held-out = 9,537 proteins / 364 genomes, nats per masked residue (fixed 15% masks, seed 2026).
Training seeds 42-44. Reference arms already measured (N.96.6-7): pretrained 2.63183; unlocked s42-44 BEST.

**Locks (one strength each, Evo-2 headline values).**
- SpecDef on the 48 attention output projections (attn.out_proj, 1,536 x 1,536; the write-side projection of every
  block, as Evo-2's 32 out_filter_dense / out_proj), k = 25, alpha = 1e5: W~ = U Sigma~ V^T (top 25 singular values
  x alpha), C = U (Sigma Sigma~^-1) U^T, built in f64 from the pretrained weights, stored fp32 (L1) or f64 (L2).
- Compensation-free lock, alpha = 2^32, 25 channels per block: in each of the 48 attention blocks the 25 input
  channels of out_proj with the largest column norm; producer = the matching value row of the fused qkv projection
  (rows 2d..3d of layernorm_qkv.1), divided by alpha; consumer = the out_proj column, multiplied by alpha. Exact: ESM3
  normalises only q and k (q_ln, k_ln), the value path has no bias and no normalisation, and attention mixes positions,
  not channels (the Evo-2 attention-block case). The first block's geometric attention is not locked (its output is
  zeroed without structure input).

**Arms** (3 seeds unless stated; run dirs results/n97_esm3_<arm>_s<seed>):
| arm | lock | attacker | what trains |
|---|---|---|---|
| sd_naive | SpecDef | naive | everything, incl. C and W~ |
| sd_naive_L2 | SpecDef | naive | as sd_naive, pair in f64 with f64 optimiser states |
| sd_frozenC | SpecDef | informed | everything except the 48 C |
| sd_freeze48 | SpecDef | informed | everything except the 48 pairs (C and W~) |
| sd_fused | SpecDef | informed | none: C W~ fused in f64, evaluated (and downstream) only |
| cf_naive | compensation-free | naive | everything |
| cf_canon | compensation-free | informed | everything, after canonicalisation |
| sd_naive_lr1e-4, cf_naive_lr1e-4 | both | naive | as naive, lr 1e-4, s42 only; reference = unlocked lr 1e-4 s42 (N.96.7) |

**Release checks (no training):** SpecDef release at L1 and with the pair rounded to bf16 (serving); fused
reconstruction error max|C W~ - W| and held-out loss; compensation-free release exactness (tensor-level products and
held-out loss, fp32 and bf16); canonicalisation: canon(locked) vs canon(original), every tensor, bit-identity.
Canonicalisation = for every channel j of every attention block, s = sqrt(||c_j|| / ||r_j||) rounded to a power of
two, r_j <- s r_j, c_j <- c_j / s (each pair is disjoint, so one pass is the fixed point); it uses only the
architecture, not the locked channels or alpha.

**Held-out decision rules (as Evo-2).** Genome-cluster bootstrap, 10,000 draws, training seeds resampled within arms,
n = 3 training seeds. A lock **holds** when the BEST - pretrained CI is not entirely below 0. Informed attacks are
compared with unlocked: **equivalent** when the BEST - unlocked CI lies inside +-0.015 nats (the ESM3 margin is set to
the same fraction of the unlocked gain as Evo-2's +-0.03 bits/base: 0.03/0.269 = 11%; 11% of 0.134 = 0.015). Also
reported: fraction of the unlocked gain recovered, (pre - arm)/(pre - unlocked).

**Downstream (as Evo-2, protein version of the same HVUE tasks).**
- Data: the Evo-2 HVUE v2 rows (Host Tropism hard_70_1000bp; Pathogenicity and Transmissibility hard_capped_1000bp;
  train/dev/test unchanged; test scored on the same allclean masks). Each 1,000-nt fragment is translated in all six
  frames (standard code; codons with ambiguous bases -> X) and the longest stop-free stretch is the protein input
  (ties: frame order +1,+2,+3,-1,-2,-3). Every row is kept, so labels, splits and masks align exactly.
- Classifier = scripts/hvue_lora_v2.py protocol: rank-16 LoRA (scaling 2) on every nn.Linear of the 48 blocks' attention
  (qkv, out_proj) and feed-forward (both linears), base frozen; head BatchNorm + Linear on mean-pooled final-norm hidden
  states; AdamW lr 1e-4, wd 0, micro-batch 8 x accum 4, up to 4,000 micro-steps, dev AUROC every 500, patience 4, split
  clipping 1.0; threshold from dev; test AUROC on the allclean mask; SpecDef checkpoints fused before LoRA (Evo C8a);
  degenerate-feature rule as Evo (counts as diverged, AUROC 0.5). Necessary difference: mean-pooling over residue
  positions only (Evo pools over every position; its inputs are almost all exactly 1,000 nt, ESM3 proteins vary).
- Checkpoints: BEST of every 3-seed arm and of unlocked s42-44, classifier seeds 0-2; pretrained seeds 0-5; sd_fused
  seeds 0-2. The lr 1e-4 robustness runs are language-model only (as Evo-2's robustness screen).
- Analysis = scripts/analysis/probe_mixed.py model (AUROC_clean ~ arm + (1|training cluster) + (1|classifier seed)),
  margin +-0.02 AUROC. Contrasts: unlocked, sd_naive, sd_naive_L2, cf_naive, sd_fused vs pretrained; sd_frozenC,
  sd_freeze48, cf_canon vs unlocked.

**Compute and timing.** ~20 training runs x ~50 min (~17 GPU-h) + ~40 evaluations + 216 classifier runs (~45-50
GPU-h; to be timed). Allocation 1126108 ends 21:20 today; the next (1128552) is estimated to start 2026-11-11 22:00.
Order: release checks, training runs, then downstream (pretrained and unlocked first). Not in scope: alpha sweeps, LoRA
language-model attacks, Theorem-8 chain, quantised loading, L2 freeze-C.
