#!/usr/bin/env bash
# Stage 08: statistics and tables (CPU only, a few minutes). Run after stages 01-07.
#
#   bash pipelines/08_analysis.sh
#
# Outputs (results/):
#   lm_bootstrap.csv           genome-bootstrap intervals for the held-out contrasts (Evo)
#   probe_mixed.csv            classifier AUROC contrasts as crossed mixed models (Evo)
#   phase3_verdicts.md         pre-registered Evo-1 equivalence and degradation verdicts
#   n28_report.md              pre-registered Evo-2 tests (equivalence of frozen C, classifier-on-lock attack)
#   precision_report.csv       weight storage precision (fraction of weights that never change)
#   tables/*.csv               the paper's Supplementary Tables and the numbers quoted from them
# The ESM3-open reports print to the terminal (and logs/08_analysis/).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/08_analysis
A() { echo "== $1"; bash scripts/run.sh analysis "$@" 2>&1 | tee "logs/08_analysis/$(basename "$1" .py).log"; }
A scripts/analysis/lm_bootstrap.py
A scripts/analysis/probe_mixed.py
A scripts/analysis/phase3_verdicts.py
A scripts/diag/report_n28.py
A scripts/diag/report_precision.py
A scripts/analysis/esm3_report_n98.py
A scripts/analysis/esm3_report_n98_downstream.py
A scripts/analysis/make_tables.py
