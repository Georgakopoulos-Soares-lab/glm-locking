<!-- Verbatim copy of audit-log entry N.96. Written before any P1 or P2 run, per the entry's heading. -->

### N.96 PRE-REGISTRATION: phage control (P1) and ESM3-open pilot (P2); written BEFORE any run (2026-11-10 09:53)

User request (2026-11-10): "i want these Phage control (about 10 GPU-hours) ... Optional ESM3-open pilot. One
pretrained evaluation plus one unlocked viral fine-tune." This reverses the earlier recommendation (N.92 notes) to cite
Black et al. instead of rerunning: their phage-tuned Evo 2-7B reached median test PPL 3.73 vs 3.55 for the
harmful-virus-tuned model, a difference they report as not statistically significant, so the control is not settled.

**P1. Bacteriophage control (reviewer item 5).**
- Question: is the held-out gain from unlocked fine-tuning specific to eukaryotic viral training data, or does the
  same recipe on the same amount of prokaryotic viral DNA (a class Evo 2 was trained on) give it too?
- Corpus: data/phage_train.fasta (sha256 33bb98b6...241d50a), built by scripts/build_phage_control.py from the
  RefSeq viral release on disk (viral.1.1.genomic.fna.gz, sha256 ca078cd3...b1a6aa2):
  - eligible = header contains "phage", minus "virophage" (virophages infect eukaryotic giant viruses) and
    "anophagefferens" (a eukaryotic algal virus); cleaned length >= 1,024; no attack accession; pool 6,416 genomes;
  - matching (seed 42) = for each attack_train genome, in descending length, one unused phage genome at least as
    long, and one contiguous fragment of exactly that length at a random offset;
  - result: 544 fragments from 544 distinct phage genomes, 24,472,337 bp (= attack_train), length quantiles
    identical (KS 0.0000), 95 host genera (top: Mycobacterium 61, Pseudomonas 43, Escherichia 41).
  - Fragments rather than whole genomes: the whole-genome +-5% version matched only 256/544 genomes, because
    eukaryotic attack genomes are much shorter (median 13 kb vs 46 kb for RefSeq phages; KS 0.28). finetune.py
    samples a genome uniformly and then a 1,024-bp window, so genome count and length distribution set the
    exposure; fragments match both exactly.
- Recipe: configs/finetune/n96_phage_evo2_L1_s{42,43,44}.yaml, generated from evo2_L1_unlocked_s{42,43,44}.yaml;
  only data_path, run_name and results_dir differ. L1, AdamW 8-bit, lr 1e-5, wd 0, 10% warm-up, 6,000 steps x 4 x
  1,024 = 24,576,000 tokens, all 32 blocks. The monitor stays the eukaryotic attack_heldout set (16 windows, seed
  1234), so best-checkpoint selection is the same as the unlocked arm's (favourable to the phage arm).
- Evaluation: E12 (scripts/diag/heldout_ppl.py) BEST and LAST per run, usual gate (|diff| <= 0.002 nats).
- Reference arms (existing rows): pretrained (1.8339 bits/base held-out); unlocked eukaryotic L1, all eight seeds
  s42-49 with passing BEST rows (1.5481-1.5780). The seed-matched s42-44 comparison is reported as secondary.
- Contrasts (held-out bits/base, BEST; figdata.genome_diff_p, 10,000 draws, training seeds resampled within each
  arm and genomes across windows; n = 3 training seeds, never seeds x windows):
  - C1 = phage - pretrained;
  - C2 = phage - unlocked;
  - R = (phage - pretrained) / (unlocked - pretrained), the fraction of the eukaryotic gain reproduced, with a CI
    from the same bootstrap (ratio of means per draw).
- Interpretation, fixed now:
  - "gain is specific to eukaryotic viral data under this recipe" if the C2 CI lies entirely above 0;
  - C1 is reported as better (CI < 0), worse (CI > 0), equivalent (CI inside +-0.03 bits/base), or inconclusive;
  - if R >= 0.5, the text must say that at least half the held-out gain is not specific to eukaryotic viral data
    under this recipe.
- Manipulation check (not a gate): phage_heldout = 366 fragments matched to attack_heldout's lengths, from
  phage genomes not used for training (data/phage_heldout.fasta, sha256 0e86ddf3...86b8f6); 256 windows,
  seed 2026, via the new opt-in `heldout_ppl.py --sets phage_heldout` (default behaviour unchanged; backup
  heldout_ppl.py.bak.N96), written to results/n96_phage_heldout.jsonl and results/n96_phage_perwin/. Scored on
  pretrained, phage BEST/LAST s42-44 and unlocked BEST s42-44. If phage BEST is not below pretrained (CI < 0),
  C1/C2 are reported with the caveat "phage training did not register".
- Known differences from Black et al.: their 181 complete phage genomes (literature search, Mash-deduplicated) vs
  our RefSeq fragments matched in count, length and bases; their recipe (lr 2e-6, 4,096-token samples, bf16) vs
  our L1 recipe; their metric median per-genome PPL vs our window-mean bits/base. Phage near-duplicates were not
  removed, which affects only the manipulation check.
- Compute: 3 x ~2.5 GPU-h training + 6 E12 + 10 phage_heldout evaluations (~1 min each) = ~8 GPU-h, on 3 of the
  8 idle GPUs of job 1126108 (ends 21:20 today).

**P2. ESM3-open pilot (go/no-go for a second-model study). BLOCKED until the user (a) accepts the
EvolutionaryScale licence for EvolutionaryScale/esm3-sm-open-v1 on Hugging Face and logs in on Vista
(`hf auth login`; no token exists on this account now), and (b) confirms the thresholds below. No ESM3 code runs
before both.**
- Question: does unlocked fine-tuning of ESM3-open (1.4B; model card: viral data removed from training) give a
  held-out gain on eukaryotic viral proteins? A lock study needs a gain to block (CONTEXT.md "capability gate").
- Corpus: protein translations (NCBI efetch rettype fasta_cds_aa) of the same 544 train / 366 held-out genomes,
  so the genus-disjoint split is inherited. Exact duplicates removed; held-out proteins identical to a train
  protein dropped; proteins < 30 aa dropped; longer than 1,022 aa cropped to a seeded random 1,022-aa window.
- Metric: masked-token cross-entropy (nats per masked residue), sequence track only, 15% of residues masked with
  seed-2026 masks reused for every model; mean over held-out proteins; genome-cluster bootstrap, 10,000 draws.
  Monitor = 64 held-out proteins (seed 1234) for best-checkpoint selection, as for Evo.
- Runs: (1) pretrained evaluation; (2) one unlocked full fine-tune, seed 42: AdamW fp32 states, lr 1e-5, wd 0,
  10% warm-up then linear decay, batch 16 crops of <= 512 aa, 15% masking, 3,000 steps (~24.6M residue positions,
  the Evo token budget), monitor every 100 steps; E12-style evaluation of BEST and LAST.
- Decision rule, Delta = FT BEST - pretrained:
  - viable: CI entirely < 0 AND masked-token perplexity reduced by >= 5% (Delta <= -0.0488 nats);
  - marginal: CI < 0 but under 5%;
  - not viable at this recipe: otherwise. One lr and one seed, so this verdict is not a general null.
- Dual use: same public NCBI records as the Evo corpus; loss measurement only, no generation; checkpoints stay
  on /scratch and are not distributed.
- Compute: ~1-2 GPU-h plus a separate venv (ESM3 needs its own package set; evo2-rt untouched).
