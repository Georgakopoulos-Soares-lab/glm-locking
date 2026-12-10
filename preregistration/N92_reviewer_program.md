<!-- Verbatim copy of audit-log entry N.92. Written before any run of the program, per the entry. -->

### N.92 PRE-REGISTRATION: reviewer-response program (items 1-6, 3c, 8), user-approved; written BEFORE any run (2026-11-09 00:16)

- **Approval.** The user approved items 1-6 plus 3c and 8 of the reviewer list ("yes", 2026-11-09). Item 7 (transformer
  model) is deferred. Allocation: job 1126108 (8 GH200). Nothing below was launched before this entry was written.
- **Common to every training arm unless stated.**
  - 6,000 updates of 4 x 1,024 nt, warm-up 10%, clip 1.0, wd 0.
  - Precision L1 (network fp32 storage, bf16 autocast, locked pair fp32).
  - Training split 544 genomes; BEST = lowest loss on the 16 monitor windows.
  - Scoring: E12 (`scripts/diag/heldout_ppl.py`, 256 held-out + 128 genus-clean windows) on BEST and LAST, with the
    0.002-nat reproduction gate. A run failing the gate is excluded and reported.
  - Language-model comparisons: genome bootstrap, 10,000 draws, training seeds resampled within arm.
  - No downstream classifiers on any new arm (reviewer list; standing rule).
- **"Holds" (used throughout).** A lock holds in an arm if the genome-bootstrap 95% CI of (best held-out loss - pretrained)
  does not lie entirely below zero. A comparison is informative only if the paired unlocked arm is significantly better
  than pretrained by the same rule.

**Item 1. LoRA language-model grid.**
- Locks:
  - Evo-2: SpecDef alpha=1e5 (`lock_evo2_a100000`) and compensation-free 2^32 (`lock_evo2_hidden_a32`).
  - Evo-1: SpecDef 3e5 (`checkpoints/lock_alpha300k.pt`) and compensation-free 2^31 (`lock_evo1_hidden_a31`).
- Target lists (by module name inside the 32 blocks; the resolved module list is recorded at smoke time):
  - ALL: every nn.Linear in the blocks. Embedding and unembedding are excluded. On SpecDef layers, adapters go on
    both W~ and C (`LockedLoRA(on_comp=True)`).
  - IN: `projections` and `inner_mha_cls.Wqkv`.
  - OUT: `out_filter_dense` and `inner_mha_cls.out_proj`. On SpecDef layers the adapter goes on W~ inside the lock
    (`LockedLoRA(on_comp=False)`); C is frozen and not adapted.
- Recipe: rank 16, LoRA alpha 32 (scaling 2), lr 1e-4, torch AdamW (fp32 states), adapters fp32, base frozen.
- Arms:
  - Evo-2: {SpecDef, compensation-free, unlocked} x {ALL, IN, OUT}.
  - Evo-1: {SpecDef, compensation-free, unlocked} x {ALL}.
- Seeds:
  - Stage 1: seed 42 for every locked arm; unlocked controls always get seeds 42-44.
  - Rule: if a locked arm holds at seed 42, add one run at lr 1e-5 (seed 42) and no more seeds. Otherwise run seeds
    43-44.
- Predictions (registered before any run):

  | targets | SpecDef | compensation-free |
  |---|---|---|
  | ALL | holds (adapter on C) | holds (adapter on producer rows) |
  | IN | lock invisible: equal to unlocked IN | holds |
  | OUT | near-unlocked | near-unlocked |

  - "Equal to unlocked" / "near-unlocked": the 95% CI of (arm - matched unlocked LoRA control) lies within
    +-0.03 bits/base, the H4 language-model margin.

**Item 2. Quantised-load check (no training).**
- Models (Evo-2): pretrained; SpecDef alpha=1e5 (unfused); compensation-free 2^32; compensation-free canonicalised.
- Modes, each applied to every nn.Linear weight (W~ and C included) by quantise -> dequantise with bitsandbytes'
  own kernels; compute as in E12:
  - NF4 with double quantisation, block 64 (the QLoRA default);
  - int8 row-wise absmax (weight part of LLM.int8);
  - bf16 storage cast of all weights.
- Score: monitor and 256 held-out windows.
- Predictions:
  - SpecDef breaks in all three modes (> +1 bit/base relative to pretrained under the same mode).
  - Compensation-free is bit-identical to unquantised in bf16 (powers of two), and breaks under NF4 and int8.
  - Pretrained loses little in each mode.

**Item 3a. Learning-rate extension of the robustness screen.**
- lr in {1e-6, 3e-7, 1e-7} x {SpecDef C trainable, compensation-free 2^32, unlocked}.
- Recipe as the screen: AdamW fp32 states (`adamw_offload`), seed 42.
- Report "holds" per cell, and "uninformative" where the unlocked run is not significantly better than pretrained.

**Item 3b. SGD and Adafactor.**
- Optimisers:
  - SGD: torch SGD, momentum 0.9, no Nesterov.
  - Adafactor: transformers, scale_parameter=False, relative_step=False, beta1=None.
- Otherwise the screen recipe.
- Step 1, lr sweep on unlocked (seed 42):
  - SGD lr in {1e-3, 1e-2, 1e-1, 1}; Adafactor lr in {3e-6, 1e-5, 3e-5, 1e-4}.
  - Best = lowest best-monitor loss (never held-out). If best is at a grid edge, extend one step outward.
- Step 2: both locks at the best lr and 10x lower (seed 42).
- Step 3: seeds 43-44 at the best lr for unlocked and both locks.
- Memory fallback, if SGD at L1 runs out of memory for a lock: move the momentum buffer to the host with the same
  update, and record it.

**Item 3c. Largest stable lr vs alpha (mechanism test).**
- SpecDef Evo-2 alpha in {1e3, 1e4, 1e5} (C trainable), plus unlocked as the reference.
- Recipe: L1, constant lr, no warm-up, NO clipping (clipping caps the step and would mask the threshold), 300 updates,
  seed 42.
- Optimisers: AdamW 8-bit states (headline) and SGD momentum 0.9.
- Unstable = monitor perplexity > 2x its pre-update value, or non-finite, at any evaluation (every 50 updates).
- Threshold:
  - Search a half-decade grid (10^(k/2)) by bracketing.
  - The threshold is the geometric mean of the largest stable and smallest unstable lr.
- Slope: least-squares fit of log10 threshold on log10 alpha over the three alphas.
- Predictions: Adam slope about -1 (update size ~lr, amplified by alpha through W~); SGD about -2 (curvature ~alpha^2).
- Interpretation fixed in advance: a match is reported as "consistent with". It is NOT reported as proof of the Hessian
  mechanism of Rosati et al. (standing rule).

**Item 4. SVD-chain timing re-measurement.**
- Configurations, all timed on the same GPU type in this allocation and documented: Evo-1, SpecDef alpha=3e5, C frozen,
  k in {2, 3, 5}, f64 factors, f64 optimiser states on the host (`f64_optimizer_offload`), network L0 (bf16 storage),
  plus an unlocked control at L0.
- 501 updates; mean s/update over updates 101-500.
- A configuration that runs out of memory is reported as such, and its time is dropped from the paper (the analytic
  parameter and memory columns stay).

**Item 5. Freeze all attention projections (Evo-2).**
- Recipe: unlocked, headline recipe (AdamW 8-bit, lr 1e-5), with every parameter of the 5 attention mixers
  (`inner_mha_cls.*`) frozen. Seeds 42-44.
- Compare with `evo2_L1_unlocked_s42-50`.
- Reading fixed in advance: the claim "a lock confined to the attention projections cannot block adaptation at this
  budget" is made only if the arm keeps >= 90% of the unlocked gain (point estimate); the CI is reported.
- The symmetry argument (non-diagonal symmetries live only in attention) is checked against Evo-2's operator code before
  any text uses it.

**Item 6. Strongest compensation-free lock (no training).**
- Construction (Evo-2): rescale every valid diagonal pair at once, including chained pairs, 25 channels per pair,
  power-of-two strength:
  - pre-mixer norm weight -> consumer columns (projections / Wqkv);
  - projections rows -> out_filter_dense columns;
  - Wqkv V-rows -> out_proj columns;
  - post-norm weight -> mlp l1/l2 columns;
  - mlp linear-branch rows -> l3 columns.
- Checks:
  - forward bit-exactness (logits on the monitor windows, bf16 and fp32);
  - canonicalisation (balancing all pairs, iterated to a fixed point) returns weights bit-identical to the canonicalised
    original, every tensor.
- Prediction: bit-identical. If not, report the difference; no training unless it fails.

**Item 8. Evo-1 naive attack at L2.**
- Recipe: SpecDef 3e5, C trainable, L2 (`network_fp32` + `locked_weights_f64` + `f64_optimizer_offload`), headline
  recipe otherwise, seeds 42-44.
- Memory is tested first. If it runs out of memory, report it, and the paper states that precision-independence is shown
  on Evo-2 only.
- Prediction: holds (as Evo-2 L2: 1.942).

**Code changes needed** (each logged when made; all backward compatible, defaults off):
- `finetune.py`:
  - `lora_specdef: none|W|WC` (LockedLoRA inside the lock);
  - `lora_save_adapters_only`;
  - `freeze_attention`.
- `heldout_ppl.py`: rebuild the LoRA structure from the run config before loading an adapter-only checkpoint, so the
  gate verifies it.
- New `scripts/diag/quant_load_eval.py`, the chained-lock script, and the 3c bracketing driver.
- Runner `cfg/run_fbx2.sh` (`run_fbx.sh` exits under `set -e` for configs with no `locked_ckpt`).
