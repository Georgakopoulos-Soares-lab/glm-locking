<!-- Verbatim copy of AUDIT N.43 (paper/ is local-only per .gitignore). Committed before any run of these arms. -->

### N.43 PRE-REGISTRATION: no-clip arms, amending Phase 1 (2026-11-04 14:38)

**Approved** by the PI on 2026-11-04, answering the N.42 escalation ("Add 3 no-clip runs"). This
supersedes D1 for these three runs only.

**Question.** Does the naive attacker's failure at large alpha depend on global gradient clipping? The
two mechanisms (N.42) make opposite predictions:
- **(i)** Global clip_grad_norm with Adam eps starves the non-locked parameters. Then removing clipping
  lets the rest of the network train.
- **(ii)** The damaged channels saturate the network, so other parameters get ~zero gradient. Then
  removing clipping changes little.

**Expected direction:** (ii). After update 0 the logged pre-clip norms are only ~10x unlocked.

**Runs** (Evo-2, L1, AdamW8bit, seed 42, 6,000 updates). Each is identical to its existing clipped twin
(`evo2_L1_trainC_s42`, `evo2_L1_hiddenA32_s42`, `evo2_L1_unlocked_s42`) except:
- `max_grad_norm: 0` (= no clipping);
- `dense_eval: true`, `checkpoint_every: 1000`;
- run_name and results_dir.

They are `evo2_L1_trainC_noclip_s42` (SpecDef alpha=1e5, trainable C), `evo2_L1_hiddenA32_noclip_s42`
(hidden 2^32) and `evo2_L1_unlocked_noclip_s42` (control).

**Code change** (`finetune.py`; backup `.bak.pre_N43`):
- `max_grad_norm <= 0` or null now means no clipping. `clip_grad_norm_` is called with max_norm=inf, which
  computes and logs the norm with a scale factor of 1.
- No existing config uses 0, so every earlier run is unaffected.
- The running Phase-1 jobs loaded the previous code.

**Smoke gate.** `evo2_L1_hiddenA32_noclip_smoke` (60 updates) must pass `dense_gate.py`. It is excluded
from analysis.

**Measurements:** as N.41.
- dense LM curve;
- T probes at saved checkpoints (seed 0; seeds 1-2 on a crossing);
- BEST HT/P/T at probe seeds 0-2;
- E12 BEST/LAST with the gate;
- movement.json.

**Rules.**
- **R-A, headline.**
  - If the no-clip SpecDef or hidden run reaches tau_LM (<= 1.70 bits/base) at any scheduled eval: the
    naive-attacker result is a clipping artifact for that lock. Escalate immediately, as under N.41 Gate
    1(b).
  - If neither reaches it: clipping is not what stops the naive attacker.
- **R-B, mechanism.** Use the "other" class of movement.json (median relative change of tensor medians).
  - (i) is supported for a lock if its no-clip run's value is >= 0.5x that of the unlocked no-clip run.
  - (ii) is supported if it is <= 0.1x.
  - Otherwise: intermediate.
  - The clipped twins (N.42 table) are reported beside them.
- **R-C, control.** Unlocked no-clip vs unlocked clipped (E12 BEST bits/base): reported.
- **Divergence label** on the dense curve (N.41 criterion).
- **Status:** n=1 each, descriptive. No security claim.
