#!/usr/bin/env bash
# Stage 00: build every dataset used in the paper (CPU only; about 30 minutes, mostly downloads).
#
#   export NCBI_EMAIL=you@example.org        # NCBI asks E-utilities clients to identify themselves
#   bash pipelines/00_data.sh
#
# Steps
#   1. attack corpus (544 train / 366 held-out eukaryotic-virus genomes), the 58-genome genus-disjoint
#      held-out subset and the length-matched phage control, from NCBI by pinned accession
#   2. ESM3-open protein corpus, from NCBI by pinned protein accession
#   3. HVUE v2 benchmark (Hugging Face, pinned revision), the class-balanced hard splits, the
#      near-duplicate-filtered ("allclean") test masks, and the protein translations for ESM3-open
#   4. verification of every file against the paper's versions
set -euo pipefail
cd "$(dirname "$0")/.."
R="bash scripts/run.sh analysis"

$R scripts/data/fetch_corpora.py
$R scripts/data/fetch_esm3_proteins.py
$R scripts/data/fetch_hvue.py
$R scripts/data/prepare_hvue_v2_splits.py --root data/hvue_v2 --out data/hvue_v2_splits --seed 0
$R scripts/diag/save_masks.py
$R scripts/data/build_hvue_protein.py
$R scripts/data/verify_data.py
