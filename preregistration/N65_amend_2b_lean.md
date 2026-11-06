<!-- Verbatim copy of AUDIT N.65 (paper/ is local-only per .gitignore). Committed before any 2B endpoint (E12 row or probe) existed. -->
### N.65 AMENDMENT to N.61 / N.62 before any 2B endpoint exists: lean 2B measurement; 2C and 4.1 shelved (2026-11-06 16:05)

**Decision.** The user, acting for the PI, approved this on 2026-11-06 ("yes", to the proposal below).
- The question that remains is whether a locked model gets its performance back within 24k updates.
- Everything else in N.61 and N.62 that does not serve that question is shelved: held in the queue, not deleted, and can
  be resumed.

**State at amendment.**
- No 2B run has finished. No E12 row or probe of any 24k run exists.
- The only 2B data seen are the dense curves through updates 5,750-8,500. These are the in-loop primary-outcome monitor;
  in every run they have stayed at or above the pre-update value.

**2B measurement, amended (8 locked runs). Unchanged:**
- the dense LM curve and steps-to-tau_LM (primary);
- the Gate 2 rules;
- E12 BEST and LAST with the reproduction gate.

**Amended:**
1. **BEST Transmissibility probes at probe seeds 0-2 are run first.** These are tau_T, the secondary outcome.
2. **BEST HT and P probes at probe seeds 0-2 run only if allocation time remains** after (1) and the E12 rows. If they do
   not run, the report says so, and the brief's "probe seeds 0-2 on every trained arm" is then met for T only.
3. **The checkpoint T probes (4k-20k + LAST) are held.** A run's six are released only if either condition holds:
   - its dense curve goes below its pre-update value at any eval after update 0;
   - the mean of its BEST T probes over seeds 0-2 is >= pretrained (0.813).

   Otherwise steps-to-tau_T is reported as "not reached (BEST T below pretrained; checkpoints not probed)".

**Shelved (held):**
- **2C** (`evo2_L1_unlocked_adamw32_lr1e-5_24k_s42`): its fine-tune, E12 and probes. The 2B cost multipliers use the 6k
  references, as N.61 already defined.
- **Phase 4.1:** the 3 runs, their E12 rows and their probes. Gate RG had failed (N.64), so nothing had run.
  - Kept: the builds, the zero-training E12 references and the 9 m32 comparator E12 rows. They are reported as data, not
    as a 4.1 verdict.
  - The N.64 proposals (gate amendment, E12 storage-dtype option, size-matched lock) are not pursued.

**Queue** (backups `*.bak.N65`):
- HOLD on: fx 342, fx 359-360, fx 361-414, fx 431-443; fq 559-561, 586-588, 613-615 (2C) and fq 616-624.
- Priority: 2B E12 (fx 343-358); then the 24 BEST T probes (fq 537, 540, ..., 612); then the rest of fq 535-615 (HT/P);
  then the 2A tail.
