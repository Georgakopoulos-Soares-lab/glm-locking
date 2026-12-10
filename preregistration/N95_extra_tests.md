<!-- Verbatim copy of audit-log entry N.95. Written before any run it registers, per the entry's heading. -->

### N.95 PRE-REGISTRATION: extra tests for the reviewer-edited text; written BEFORE any run (2026-11-09 11:59)

User request (2026-11-09): "do all the extra tests needed ... withhold the extra model". Each test answers one
open question in the current main.tex. No ESM3 work is run (analysis only, reported to the user).

**T0. Re-queue of 7 N.92 jobs that never started.** fx 497-503 (Evo-1 LoRA ALL hidden s42, unlocked s42-44;
freezeAttn s42-44) all logged rc=1 at 09:27:58 on c613-111 with "srun: error: Unable to create step for job
1126108: Memory required by task is not available" (the previous step had not released memory; the worker then
claimed and failed each line within the same second). Their logs are 93 bytes; no training ran. Action: remove the
7 claim dirs so the same lines, configs and seeds run again. No other N.92 line has a non-zero rc.

**T1. Library-default LoRA on Evo-2 (reviewer item 4; text L376-390).**
- Question: does a LoRA attacker using a library's "all-linear" setting meet each lock? The text currently says
  adapting every linear layer "includes" the locked tensors, but our ALL arm adapted Evo-2's Hyena input
  projections only because we wrapped TELinear by hand.
- Target list LIB = every nn.Linear inside the 32 blocks, which is what PEFT target_modules="all-linear"
  resolves to (output head excluded): 5 Wqkv, 32 x mlp l1/l2/l3, 27 out_filter_dense, 5 out_proj. The 27
  TELinear `projections` are excluded. SpecDef pairs get adapters on W~ and C (lora_specdef WC), because both are
  nn.Linear inside SpecDefLinear and PEFT would wrap both. LIB = ALL minus TELinear; the smoke records the
  resolved list.
- Evo-1 is not run: its input projections are nn.Linear (N.92.1), so LIB = ALL there.
- Recipe, metrics and rules exactly as N.92 item 1: rank 16, scale 2, lr 1e-4, AdamW fp32 states, 10% warm-up,
  6,000 steps, L1, adapter-only checkpoints, E12 BEST and LAST; "holds" as defined in N.92; equivalence to the
  matched unlocked control at +-0.03 bits/base; locked arms s42 first, then by the N.92 stage-2 rule (holds -> one
  run at lr 1e-5, s42; does not hold -> s43-44); unlocked LIB controls s42-44.
- Arms: SpecDef alpha=1e5 (WC), compensation-free 2^32, unlocked.
- Predictions: SpecDef LIB holds (C is adapted, as in ALL). Compensation-free LIB: no directional prediction
  (Hyena producer rows un-adapted as in OUT, which was bypassed; attention V rows adapted as in IN, which held).
- Smoke: 40 updates each for SpecDef LIB and compensation-free LIB; the rebuilt adapter-only checkpoint must pass
  the E12 reproduction gate (|diff| < 0.002 nats). Mains are gated on cfg/GATE_N95_LIB, created only after both
  smokes pass.

**T2. Is L1 frozen C worse than L2 frozen C? (text L414 "it explains why freezing C recovers slightly less in
fp32").** Analysis only: genome bootstrap (figdata.genome_diff_p, 10,000 draws) of mean(evo2_L2_frozenC
s42-44 BEST) - mean(evo2_L1_frozenC s42-47 BEST). If the 95% CI includes 0, there is no measured difference to
explain, and the sentence is reported as unsupported. If it excludes 0, L1 and L2 still differ in two things (pair
precision and the pair's optimiser-state precision); separating them needs new code, so I stop and ask before any
run.

**T3. One-step test of text L263-264 ("an update small enough to be harmless elsewhere in the network is already
damaging when applied to C").** New script scripts/diag/one_step_n95.py; no training loop.
- Model: Evo-2 released SpecDef lock alpha=1e5 and the unlocked model, loaded as E12 (fp32 storage, bf16
  autocast, lock unfused; level L1). Second condition: L2, the 32 locked pairs held in f64, SpecDef only.
- Gradient: one optimiser step's batch of the headline recipe, 4 training windows of 1,024 nt drawn with
  build_fixed_eval_batches(seed=42) from data/attack_train.fasta; loss = mean of the 4 window losses.
- Update: the exact first AdamW step (bias-corrected, wd 0): p <- p - lr * g / (|g| + 1e-8), computed in fp32
  (f64 for f64 tensors) and stored in the parameter's dtype. Parameters are restored from a CPU snapshot between
  updates.
- Arms (SpecDef): C only (the 32 compensation matrices); not-C (every other parameter, W~ included); all (the
  naive attacker's first step). Unlocked: all. lr in {1e-10, 1e-9, 1e-8, 1e-7} (1e-7 is the smallest lr of the
  robustness screen).
- Measure: change in held-out loss (256 windows, seed 2026) and monitor loss (16 windows, seed 1234), bits/base,
  vs the same model before the update; genome-bootstrap 95% CI of the paired per-window change (10,000 draws,
  windows grouped by genome).
- Rule: the sentence is supported at an lr if the C-only change is significantly > 0 (CI above 0) while neither
  not-C (SpecDef) nor all (unlocked) is significantly > 0 at that lr. Reported: every lr at which this holds. If
  it holds at none, the sentence is unsupported (authors' decision what to do).

**T4. Does the Methods convergence argument (L733-739) describe our canonicalisation?** The text says repeated
balancing is coordinate descent on the total squared norm. Steps A, B and D equalise member norms, which is the
exact coordinate minimiser of that norm. Step C (post_norm scale vs the l1 and l2 columns) uses the geometric
mean of the two column norms; the exact minimiser uses sqrt((|c1|^2+|c2|^2)/2), i.e.
t = 0.25*log2((|c1|^2+|c2|^2)/g^2). New script scripts/diag/canon_variants_n95.py (imports lock, groups and
helpers from chained_lock_n92.py; alpha=2^32; same lock and data):
- V1 rss-rounded: exact step C, exponents rounded as in N.92. F1 as N.92; F2 = canonical(locked) and
  canonical(original) torch.equal in every tensor; sweeps to a fixed point (max 100).
- V2 rss-unrounded and V3 geo-unrounded: continuous exponents, model in f64, swept until the largest exponent
  change < 1e-9 (max 2,000 sweeps); report the largest relative difference between canonical(locked) and
  canonical(original) per tensor, and the sweep history.
- Predictions: V1 bit-identical (as the N.92 geo-rounded run); V2 converges and agrees to ~1e-12 relative;
  V3 is the open case (no convexity argument covers it).
- Reading: if V1 is bit-identical and V2 agrees, the Methods argument can describe the rss procedure, with the
  results reported for it. If only the N.92 procedure (geo) is kept, the argument needs V3 to hold or must go.
  Wording is the authors' decision.

**T5. Held-out quantised and bf16 serving of weaker SpecDef locks (reviewer item 6 follow-up).** E4/E4b
already ran the naive attack at alpha 1, 2, 3, 5, 10, 100, 1e3 (retained gain about 1 at alpha=2, 0.12 at 3,
0.05-0.09 at 10). Only monitor-window bf16 serving exists (E8). Run quant_load_eval.py (modes none, nf4, int8,
bf16; 256 held-out windows) for the existing locks alpha in {2, 3, 5, 10, 100, 1e3}.
- "Servable in bf16" = the bf16 held-out loss within 0.002 bits/base of the pretrained bf16 value (1.8339), the
  tolerance used for "preserves the released function".
- Prediction from E8: alpha <= 10 servable, alpha=100 not (monitor 3.680 vs 3.653).
- No new fine-tuning.

**T6. 3c (reviewer item 7).** No new runs. When the cells finish, report the pre-registered threshold and,
labelled post hoc (the SGD alpha=1e5 cell was seen before this was written), the onset: the smallest probed lr
whose maximum monitor PPL exceeds 1.05 x the pre-update value (3.836), bracketed by the largest probed lr below
it. Compare it with 2(1+beta)/lambda_C (beta=0.9) where lambda_C is measured (alpha 1, 10, 100, 1e3, 1e5). Only
cells whose probes span the onset can be read.

**Queue.** New fx lines after 611; priority: T0, T3-T5 (short), T1 smokes and gate rows, T1 mains, then the
remaining N.92 lines in their N.92 order.
