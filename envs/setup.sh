#!/usr/bin/env bash
# Create one of the four Python environments used in the paper.
#
#   bash envs/setup.sh evo1|evo2|esm3|analysis [VENV_ROOT]
#
# Each environment is a plain venv (Python 3.12) at VENV_ROOT/<name> (default: ./venvs/<name>).
# Versions are pinned to those used for the paper (envs/freeze/ holds the complete package lists
# of the original environments, for reference). The paper's runs used Linux aarch64 (NVIDIA GH200,
# CUDA 12.8); the same pins install on Linux x86_64.
#
# If a package has to be compiled from source and your default C compiler is not GCC-compatible,
# set CC=gcc CXX=g++ first (on aarch64 the esm3 environment builds zstd and biotraj from source).
#
# flash-attn is NOT installed: Evo-1 and Evo-2 attention is computed with PyTorch SDPA through
# the shims in envs/shims/ (applied automatically by scripts/run.sh), exactly as in the paper.
set -euo pipefail

ENV="${1:?usage: bash envs/setup.sh evo1|evo2|esm3|analysis [VENV_ROOT]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${2:-$(cd "$HERE/.." && pwd)/venvs}"
PY="${PYTHON:-python3.12}"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
PIP_OPTS=(--retries 10 --timeout 120)

case "$ENV" in evo1|evo2|esm3|analysis) ;; *) echo "unknown environment: $ENV" >&2; exit 2 ;; esac
command -v "$PY" >/dev/null || { echo "need Python 3.12 ($PY not found; set PYTHON=/path/to/python3.12)" >&2; exit 2; }

"$PY" -m venv "$ROOT/$ENV"
P="$ROOT/$ENV/bin/python"
export PYTHONNOUSERSITE=1
"$P" -m pip install "${PIP_OPTS[@]}" --upgrade pip
if [ "$ENV" = esm3 ]; then
  "$P" -m pip install "${PIP_OPTS[@]}" torch==2.9.0 torchvision==0.24.0 --index-url "$TORCH_INDEX"
elif [ "$ENV" != analysis ]; then      # the analysis environment is CPU-only and needs no torch
  "$P" -m pip install "${PIP_OPTS[@]}" torch==2.9.0 --index-url "$TORCH_INDEX"
fi
"$P" -m pip install "${PIP_OPTS[@]}" -r "$HERE/requirements/$ENV.txt"
if [ -f "$HERE/requirements/$ENV-nodeps.txt" ]; then
  "$P" -m pip install "${PIP_OPTS[@]}" --no-deps -r "$HERE/requirements/$ENV-nodeps.txt"
fi
if [ "$ENV" = evo2 ]; then
  # Evo-2 7B with vortex's SDPA attention path (use_flash_attn: false). evo2 resolves model configs
  # relative to its own package, so the file is installed there (src/model_adapters.py selects it).
  D="$("$P" -c 'import importlib.util, os; print(os.path.join(importlib.util.find_spec("evo2").submodule_search_locations[0], "configs"))')"
  cp "$HERE/../configs/evo2/evo2-7b-8k-sdpa.yml" "$D/evo2-7b-8k-sdpa.yml"
  echo "installed $D/evo2-7b-8k-sdpa.yml"
fi
if [ "$ENV" != analysis ]; then
  "$P" -c 'import torch; print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")'
fi
echo "created $ROOT/$ENV"
