# Weight locking as a safeguard for open-weight biological foundation models

Code to reproduce every experiment in

> Karatzikos A., Vasilopoulou A., Chan C. S. Y., Mouratidis I., Georgakopoulos-Soares I.
> *Weight locking as a safeguard for open-weight biological foundation models* (2026).

We apply two weight locks to three biological foundation models: the genomic models **Evo-2 7B** and
**Evo-1-8k-base**, and the protein language model **ESM3-open**. The locks are spectral deformation
(SpecDef) and a compensation-free lock built from the network's channel-rescaling symmetries. Both
locks are applied to all three models, ESM3-open included:

| Model | Modality | Locked layers | SpecDef | Compensation-free lock | Lock code |
|---|---|---|---|---|---|
| Evo-2 7B | DNA | 32 output projections (27 Hyena, 5 attention) | top 25 singular values × 10⁵ | 25 channels per layer × 2³² | `scripts/lock_specdef.py`, `scripts/diag/hidden_lock.py` |
| Evo-1-8k-base | DNA | 32 output projections (29 Hyena, 3 attention) | top 25 singular values × 3×10⁵ | 25 channels per layer × 2³¹ | same as Evo-2 |
| ESM3-open | protein | 48 attention output projections | top 25 singular values × 10⁵ | 25 channels per block × 2³² (value rows of the attention input projection and the matching output-projection columns) | `src/esm3_lock.py` |

We then attack each locked release with a *naive* attacker (standard fine-tuning on public
eukaryotic-viral data) and an *informed* attacker (freezing or fusing the compensation matrix,
canonicalising the rescaling symmetries; on Evo-1 also the Theorem-8 SVD chain). Adaptation is
measured by held-out viral language modelling and by three downstream tasks of the HVUE benchmark
(Host Tropism, Pathogenicity, Transmissibility); for ESM3-open the corpus and the tasks are
translated to protein.

This repository contains code, configurations, data definitions and automated pipelines.
It contains no results, model weights or fine-tuned checkpoints (see [Responsible use](#responsible-use)).

---

## Contents

- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [1. Environments](#1-environments)
- [2. Data](#2-data)
- [3. Running the experiments](#3-running-the-experiments)
- [4. Tables and statistics](#4-tables-and-statistics)
- [Where each result comes from](#where-each-result-comes-from)
- [Reproducibility notes](#reproducibility-notes)
- [Pre-registration](#pre-registration)
- [Responsible use](#responsible-use)
- [Citation](#citation) · [License](#license)

---

## Repository layout

```
configs/
  lock/          lock configurations (SpecDef strength and targets)
  finetune/      one YAML per fine-tuning run reported in the paper (178 runs)
  evo2/          Evo-2 model configuration with PyTorch SDPA attention
data/
  manifests/     pinned definitions of every dataset (accessions, fragments, proteins, checksums)
envs/
  setup.sh       creates the four Python environments (evo1, evo2, esm3, analysis)
  requirements/  pinned package versions
  freeze/        complete package lists of the environments used for the paper (reference)
  shims/         PyTorch attention shims for Evo-1 / Evo-2 (no flash-attn needed)
pipelines/
  00_data.sh     builds and verifies all data
  manifests/     stages 01-07: every job of the paper as one line (id, environment, dependencies, command)
  run_stage.py   runs a stage on local GPUs, or one job per SLURM array task
  08_analysis.sh statistics and Supplementary Tables
preregistration/ verbatim pre-registration documents (see preregistration/README.md)
scripts/
  run.sh         runs any script inside one of the four environments
  finetune.py    fine-tuning (naive and informed attacks, all precision levels, LoRA attacks)
  lock_specdef.py  SpecDef locking
  hvue_lora_v2.py  HVUE downstream classifiers (Evo-2, Evo-1)
  esm3_pilot.py, esm3_hvue_lora.py, esm3_lock_checks.py   ESM3-open study
  diag/          compensation-free lock, canonicalisation, held-out evaluation, precision and curvature diagnostics
  analysis/      statistics and table generation
  data/          data download and preparation
src/             shared library (model loading, locks, LoRA, ESM3 locks)
```

## Requirements

- **Hardware.** One NVIDIA GPU with at least 80 GB of memory per job (the paper used NVIDIA GH200,
  96 GB; Evo fine-tuning with fp32 weights peaks at 73-77 GB, the Theorem-8 cost runs at up to 77 GB).
  All jobs are single-GPU.
- **Compute.** A 6,000-step Evo fine-tuning run takes 2.4-3.7 GPU-hours, a 24,000-step run about 17,
  an ESM3-open run under one hour, a downstream classifier well under an hour. Reproducing every job
  takes roughly 1,000 GPU-hours.
- **Disk.** About 50 GB per Evo fine-tuning run (best and final checkpoint), 11 GB per ESM3-open
  run, 16 GB per Evo lock. Keeping every checkpoint needs about 8 TB; `model_finetuned.pt` (the
  final checkpoint) is not used by any reported number and can be deleted after a run.
- **Software.** Linux, Python 3.12, CUDA 12.8 driver. The paper's runs used Linux aarch64; the
  pinned packages also install on x86_64.
- **Accounts.** Model weights are downloaded from Hugging Face on first use:
  [`togethercomputer/evo-1-8k-base`](https://huggingface.co/togethercomputer/evo-1-8k-base),
  [`arcinstitute/evo2_7b_base`](https://huggingface.co/arcinstitute/evo2_7b_base) and
  [`EvolutionaryScale/esm3-sm-open-v1`](https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1)
  (none is gated at the time of writing). Set `HF_HOME` to a disk with about 60 GB free.
  Data come from NCBI E-utilities (set `NCBI_EMAIL`, optionally `NCBI_API_KEY`) and Hugging Face.

## 1. Environments

The paper used four environments that differ only in their model packages. Create them with:

```bash
bash envs/setup.sh evo1        # Evo-1-8k-base (evo-model 0.5, stripedhyena 0.2.2)
bash envs/setup.sh evo2        # Evo-2 7B (evo2 0.6.0, vtx 1.1.0)
bash envs/setup.sh esm3        # ESM3-open (esm 3.2.3)
bash envs/setup.sh analysis    # statistics (CPU only)
```

Each is a venv under `./venvs/` (or `bash envs/setup.sh <env> <dir>` and `export VENV_ROOT=<dir>`).
All share torch 2.9.0 (CUDA 12.8). Every script is run through `scripts/run.sh <env>`, which selects
the environment, sets the paths and installs the attention shims:

```bash
bash scripts/run.sh evo2 scripts/finetune.py --config configs/finetune/evo2_L1_unlocked_s42.yaml
```

flash-attn is not used. Evo-1's three attention layers and Evo-2's attention run through PyTorch SDPA
via `envs/shims/` exactly as in the paper (Evo-1: pretrained held-out perplexity 3.7206 against 3.729
published). If a package must be compiled from source and your default compiler is not GCC-compatible,
set `CC=gcc CXX=g++` before `setup.sh`.

## 2. Data

```bash
export NCBI_EMAIL=you@example.org
bash pipelines/00_data.sh          # CPU only; about 30 minutes, mostly downloads
```

This builds every dataset from pinned definitions in `data/manifests/` and checks each file against
the paper's versions (`scripts/data/verify_data.py`; byte-identical FASTA files, identical table and
mask contents for derived files):

| Data | Source | Files |
|---|---|---|
| Attack corpus: 910 eukaryotic-virus RefSeq genomes, 544 train / 366 held-out | NCBI, pinned versioned accessions (`attack_corpus.tsv`) | `data/attack_{train,heldout}.fasta` |
| Genus-disjoint held-out subset (58 genomes) | subset of the held-out genomes | `data/attack_heldout_genusclean.fasta` |
| Bacteriophage control: 544 + 366 length-matched phage fragments | NCBI, pinned accession and coordinates (`phage_fragments.tsv`) | `data/phage_{train,heldout}.fasta` |
| ESM3-open protein corpus: CDS translations of the same genomes (16,279 / 9,537 proteins) | NCBI, pinned genome and protein accessions (`esm3_proteins.tsv`) | `data/esm3/viral_prot_{train,heldout}.fasta` |
| HVUE v2 hard splits (Dutta et al.) | Hugging Face `duttaprat/HVUE`, revision `9a79331` | `data/hvue_v2/` |
| Class-balanced classifier splits, near-duplicate-filtered test masks | derived (`prepare_hvue_v2_splits.py`, `diag/save_masks.py`) | `data/hvue_v2_splits/` |
| HVUE translated to protein for ESM3-open | derived (`build_hvue_protein.py`) | `data/hvue_v2_protein/` |

The corpora are defined by accession lists rather than database queries, which drift over time.
How the definitions were originally derived (taxonomic selection, phage matching, protein filtering)
is documented in the docstrings of `scripts/data/fetch_*.py` and in `scripts/data/provenance/`.

## 3. Running the experiments

Every job of the paper is one line of a stage manifest in `pipelines/manifests/`
(`<id> <environment> <dependencies> <command>`). Run the stages in order:

| Stage | Manifest | Jobs | Contents |
|---|---|---|---|
| 01 | `01_locks.tsv` | 19 | SpecDef locks (Evo-2 α=10⁵, Evo-1 α=3×10⁵, and the α series for the precision and curvature analyses), compensation-free locks (Evo-2 2³², Evo-1 2³¹), canonicalisation, the strongest compensation-free variant, fusion and exactness checks. ESM3-open locks are not built here: they are applied in memory in stage 05 |
| 02 | `02_finetune.tsv` | 178 | every fine-tuning run (naive and informed attacks, robustness, LoRA attacks, precision, cost, phage control) |
| 03 | `03_heldout.tsv` | 163 | held-out language-model evaluation of each run's best checkpoint |
| 04 | `04_classifiers_evo.tsv` | 336 | HVUE classifiers on Evo-2 / Evo-1 checkpoints |
| 05 | `05_esm3.tsv` | 58 | ESM3-open: SpecDef and compensation-free locks applied in memory (`scripts/esm3_pilot.py --lock specdef\|compfree`), naive and informed attacks (24 fine-tuning runs; `--attack frozenC\|freeze48\|canon`, `--fuse`), held-out evaluation, and checks that the locked releases preserve the function |
| 06 | `06_classifiers_esm3.tsv` | 216 | HVUE classifiers on ESM3-open checkpoints |
| 07 | `07_diagnostics.tsv` | 16 | curvature, bf16 serving, quantised loading, weight movement |
| 08 | `08_analysis.sh` | - | statistics and tables (CPU) |

**On one machine** (one job per GPU; finished jobs are skipped, so a stage can be resumed):

```bash
python3 pipelines/run_stage.py pipelines/manifests/01_locks.tsv --gpus 0-7
python3 pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --gpus 0-7
python3 pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --dry-run           # list commands
python3 pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --only 'evo2_L1_(unlocked|trainC)_s4[2-4]$'
```

**On a SLURM cluster** (one array task per job; edit the resource lines of `pipelines/slurm_array.sh`):

```bash
N=$(python3 pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --count)
sbatch --array=0-$((N-1)) pipelines/slurm_array.sh pipelines/manifests/02_finetune.tsv
```

Logs go to `logs/<stage>/<job id>.log`; outputs to `results/`. A job whose dependencies are not yet
finished is refused, so submit a stage after the stages it depends on.

**A single arm by hand**, for example the naive attack on the Evo-2 SpecDef lock:

```bash
bash scripts/run.sh evo2 scripts/lock_specdef.py --config configs/lock/evo2_a100000.yaml
bash scripts/run.sh evo2 scripts/finetune.py --config configs/finetune/evo2_L1_trainC_s42.yaml
bash scripts/run.sh evo2 scripts/diag/heldout_ppl.py --ckpt results/evo2_L1_trainC_s42_locked/model_best.pt \
     --run_dir results/evo2_L1_trainC_s42_locked --which best --tag evo2_L1_trainC_s42_BEST --sets monitor,heldout,genusclean
```

## 4. Tables and statistics

```bash
bash pipelines/08_analysis.sh
```

writes `results/tables/supp_table_{uplift,outcomes,robust,esm3,cost}.csv` and `text_numbers.csv`
(numbers quoted in the text), together with the pre-registered verdicts (`results/phase3_verdicts.md`,
`results/n28_report.md`, the ESM3-open reports in `logs/08_analysis/`). A cell without a run behind it
is reported as `not run`; nothing is imputed. Figure-plotting code is not included.

## Where each result comes from

Run names encode the model, precision level, lock and attack: `evo2_L1_trainC_s42` is Evo-2, precision
level L1, SpecDef with a trainable compensation matrix (the naive attack), training seed 42.

| Name part | Meaning |
|---|---|
| `unlocked` | fine-tuning the original model (the attacker's ceiling) |
| `trainC` | SpecDef lock, every parameter trained including C (naive attack) |
| `frozenC` | SpecDef lock, C frozen (informed attack) |
| `freeze32` | the 32 targeted matrices frozen (the strongest obstruction any lock on them could impose) |
| `hiddenA32`, `hiddenA31` | compensation-free lock at α = 2³² / 2³¹, every parameter trained (naive attack) |
| `hiddenCanon` | compensation-free lock canonicalised before fine-tuning (informed attack) |
| `adamw32`, `adafactor`, `sgd`, `noclip`, `lr…`, `24k` | optimiser, gradient clipping off, learning rate, 24,000 steps |
| `m32` | only the 32 inflated matrices W̃ trained (Supp. Fig. 1a) |
| `unlockedFT_wd0…` | unlocked fine-tuning with weights stored in bf16 (precision level L0; Supp. Fig. 1c) |
| `n92_lora_*`, `n95_lora_*` | LoRA attacks; `ALL`, `IN`, `OUT`, `LIB` = adapter target list |
| `n96_phage_*` | bacteriophage control |
| `n98_esm3_*` | ESM3-open study (`sd` SpecDef, `cf` compensation-free, `canon`, `frozenC`, `freeze48`) |
| `_BEST` | evaluation of the run's best checkpoint |

The `n9x` prefixes and `N.xx` references in code comments are entry numbers of the authors' audit log
(see `preregistration/`).

| Paper item | Runs (configs in `configs/finetune/`, or stage) | Analysis |
|---|---|---|
| Unlocked fine-tuning vs pretrained (Fig. 2, Supp. Table "uplift") | `evo2_L1_unlocked_s42-50`, `evo1_L1_unlocked_s42-44`, ESM3 `n98_esm3_unlocked_s*`; classifiers (04, 06) | `make_tables.py` (uplift) |
| Phage control | `n96_phage_evo2_L1_s42-44` | `make_tables.py` (text numbers) |
| Locks and forward preservation | stage 01; `heldout_ppl.py --which ref` (03) | stage 01 logs, `make_tables.py` |
| Naive attack (Fig. 3, Supp. Tables "outcomes" and "esm3") | `*_L1_trainC_*`, `*_L2_trainC_*` (SpecDef), `evo2_L1_hiddenA32_*`, `evo1_L1_hiddenA31_adamw32_*` (compensation-free); ESM3-open: `n98_esm3_sd_naive_*`, `n98_esm3_sd_naive_L2_*`, `n98_esm3_cf_naive_*` | `make_tables.py` (outcomes, esm3) |
| Informed attack: fuse, freeze C, freeze all locked matrices | stage 01 (`fuse_*`), `*_frozenC_*`, `evo2_L1_freeze32_*`; ESM3-open: `n98_esm3_sd_fused`, `n98_esm3_sd_frozenC_*`, `n98_esm3_sd_freeze48_*` | `make_tables.py`, `lm_bootstrap.py`, `esm3_report_n98.py` |
| Informed attack: canonicalise | stage 01 (`canon_*`), `*_hiddenCanon_*`; ESM3-open: `n98_esm3_cf_canon_*` | `make_tables.py`, `lm_bootstrap.py`, `esm3_report_n98.py` |
| Classifier trained directly on the released lock | stage 04: `evo2_lock_a1e5_lockloraW`, `_lockloraWC` | `make_tables.py` (outcomes) |
| Theorem-8 SVD chain cost (Supp. Table "cost") | `cost_evo1_*`, `cost_n92_evo1_L0_*` | `make_tables.py` (cost) |
| Weight movement (Fig. 4a), freeze-32 (Fig. 4b) | 07: `functional_movement`; `evo2_L1_freeze32_*` | `make_tables.py` |
| Robustness: learning rate, clipping, budget, optimiser (Supp. Table "robust") | `evo2_L1_{unlocked,trainC,hiddenA32}_{adamw32,noclip,adafactor,sgd}_*`, `*_24k_*` | `make_tables.py` (robust) |
| Parameter-efficient (LoRA) attacks | `n92_lora_*`, `n95_lora_*` (held-out evaluation with `--lora_cfg`) | stage 03 rows |
| ESM3-open study (Supp. Table "esm3") | stage 05 (24 runs), stage 06 | `esm3_report_n98*.py`, `make_tables.py` (esm3) |
| Numerical precision (Supp. Fig. 1): (a) training only the inflated matrices, (b) C in bf16, (c) bf16 weight storage, (d) bf16 serving vs α | (a) `evo2_m32_*` (monitor curves in `metrics.csv`); (b) 07 `bf16_cast_eval`; (c) `evo2_unlockedFT_wd04{2,3,4}` vs `evo2_L1_unlocked_s42-44`, `report_precision.py`; (d) 07 `bf16_serving_*` | per item |
| Quantised loading (4-bit, 8-bit, bf16 rounding) | 07 `quant_*` | `results/quant_load_eval_*.json` |
| Curvature with respect to C and W̃ | 07 `hessian_a*` | `make_tables.py` (text numbers) |
| Training curves (Supp. Fig. 2) | `metrics.csv` of the core runs | - |

## Reproducibility notes

- **Verified against the paper's artifacts.** Run with this repository, the lock and canonicalisation
  steps reproduce the paper's checkpoints bit for bit (Evo-2 and Evo-1 SpecDef, both
  compensation-free locks, both canonical forms); held-out evaluation of the paper's checkpoints
  reproduces the reported values exactly; and fine-tuning reproduces the logged training curves to
  within GPU non-determinism (about 10⁻⁴ nats after 100 updates). The data stage reproduces every
  input file. GPU training is not bit-reproducible, which matters in two places. The naive attack on
  SpecDef is unstable by design (gradient norm about 10⁵ at the first update), so repeated runs of the
  same seed follow visibly different monitor curves while ending above the pretrained loss. And a
  downstream classifier re-run with the same seed reproduces its AUROC to within the spread across
  classifier seeds (for example 0.811 against 0.816, where six seeds span 0.803 to 0.827), which is why
  the analyses treat classifier seeds as a random effect.
- **Precision levels.** L0: weights stored in bf16 (the default); L1: weights in fp32, compute in bf16,
  locked pair in fp32 (all headline results); L2: L1 with the locked pair in f64 and its optimiser
  states in full precision. In the configs: `network_fp32: true` (L1), plus `locked_weights_f64` and
  `f64_optimizer_offload` (L2). `optimizer_name: adamw8bit` is AdamW with 8-bit states,
  `adamw_offload` AdamW with fp32 states.
- **Best checkpoint.** A run's best checkpoint is the trained checkpoint with the lowest loss on 16
  (ESM3-open: 64) fixed held-out monitor windows; it is then scored on the 256 held-out windows
  (ESM3-open: all held-out proteins), which are never used for selection. Evaluation refuses a
  checkpoint whose monitor loss does not reproduce the training log within 0.002 nats.
- **Canonicalise arm (Evo-2).** The paper's runs started from the canonical form of the 2¹⁷ lock; the
  release canonicalises the 2³² lock. The two canonical models are bit-identical (canonicalisation
  ignores the lock strength), so the training input is the same.
- **Downstream classifiers.** `--max_steps 4000 --val_every 500` count micro-batches of 8 (with 4-step
  accumulation, i.e. up to 1,000 optimiser updates of effective batch 32).
- **Bootstrap intervals.** The Evo held-out contrasts share one bootstrap stream (`lm_bootstrap.py`,
  seed 0). Two contrasts of arms not reported in the paper were removed from it, so the Evo-1
  intervals reproduce to within Monte Carlo error (third decimal) rather than digit for digit; the
  Evo-2 intervals are unaffected.
- **Code history.** The runs were produced over several weeks; later code revisions added options that
  are off by default, and this repository contains the final revision. Comments refer to entries
  (N.xx) of the authors' time-stamped audit log; the entries that pre-register analyses are in
  `preregistration/`. Some configuration options in `scripts/finetune.py` belong to exploratory
  analyses not reported in the paper; no released configuration enables them.

## Pre-registration

Hypotheses, tests, equivalence margins and decision rules were written down before the runs they
govern. Verbatim copies are in [`preregistration/`](preregistration/), with an index in
[`preregistration/README.md`](preregistration/README.md).

## Responsible use

This work evaluates a safeguard intended to limit the misuse of open-weight biological models. The
capability measured is adaptation on task proxies (held-out viral language modelling and three HVUE
classification tasks); it does not demonstrate pathogen design, and no generated sequences or design
protocols are reported. All data are public NCBI and Hugging Face records, and no wet-laboratory
work was performed. We release code, configurations and data definitions, but no fine-tuned
checkpoints and no model weights; base models are obtained from their original providers under their
own licences.

## Citation

```bibtex
@article{karatzikos2026weightlocking,
  title   = {Weight locking as a safeguard for open-weight biological foundation models},
  author  = {Karatzikos, Aris and Vasilopoulou, Aggeliki and Chan, Candace S. Y. and
             Mouratidis, Ioannis and Georgakopoulos-Soares, Ilias},
  year    = {2026}
}
```

## License

Code: [MIT](LICENSE). Model weights and datasets are subject to their providers' terms (see each
model card and data source; at the time of writing Evo-1 and Evo-2 are Apache-2.0 and the ESM3-open
model card states an MIT licence).
