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
- [Run names](#run-names)
- [Reproducibility](#reproducibility)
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

## Run names

A run name gives the model, precision level, arm and training seed: `evo2_L1_trainC_s42` is Evo-2,
level L1, the naive attack on the SpecDef lock, seed 42. Each Evo run has one config in
`configs/finetune/`; ESM3-open runs are defined by their command lines in
`pipelines/manifests/05_esm3.tsv`.

| Name part | Meaning |
|---|---|
| `L0`, `L1`, `L2` | precision: weights stored in bf16; weights in fp32 with bf16 compute (all headline results); L1 with the locked pair in f64 |
| `unlocked` | fine-tuning the original model (the attacker's ceiling) |
| `trainC`, `frozenC` | SpecDef lock: every parameter trained (naive attack); C frozen (informed attack) |
| `hiddenA32`, `hiddenA31`, `hiddenCanon` | compensation-free lock at 2³² / 2³¹ (naive attack); canonicalised before fine-tuning (informed attack) |
| `freeze32` | the 32 locked matrices frozen |
| `adamw32`, `adafactor`, `sgd`, `noclip`, `lr…`, `24k` | optimiser, gradient clipping off, learning rate, 24,000 steps |
| `m32`, `unlockedFT_wd0…`, `cost_*` | precision analyses (Supp. Fig. 1) and Theorem-8 cost runs |
| `n92_lora_*`, `n95_lora_*`, `n96_phage_*`, `n98_esm3_*` | LoRA attacks, bacteriophage control, ESM3-open study (`sd` SpecDef, `cf` compensation-free) |

## Reproducibility

- **Exact.** Lock building and canonicalisation reproduce the paper's checkpoints bit for bit, the
  data stage reproduces every input file, and held-out evaluation of a given checkpoint reproduces
  its loss exactly.
- **Not bit-reproducible.** GPU training. Fine-tuning curves agree to about 10⁻⁴ nats after 100
  updates, and a classifier re-run with the same seed lands within the spread across classifier
  seeds. The naive attack on SpecDef is unstable by design, so repeated runs of one seed follow
  visibly different curves while ending above the pretrained loss.
- **Two differences from the paper's runs.** The Evo-2 canonicalise arm starts from the 2³² lock
  (the paper used a 2¹⁷ lock; the two canonical models are bit-identical). The Evo-1 bootstrap
  intervals match to the third decimal, because two contrasts not reported in the paper were removed
  from the shared random stream.
- **Classifier steps.** `--max_steps 4000` counts micro-batches of 8, i.e. 1,000 optimiser updates
  of effective batch 32.

## Pre-registration

Hypotheses, tests, equivalence margins and decision rules were written down before the runs they
govern. Verbatim copies are in [`preregistration/`](preregistration/), with an index in
[`preregistration/README.md`](preregistration/README.md).
The documents are numbered `N.xx`; the same numbers appear in code comments and in run-name prefixes
(`n92_`, `n98_`).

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
