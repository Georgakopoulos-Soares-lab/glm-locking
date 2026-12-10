#!/usr/bin/env bash
# Run a repository script inside one of the paper's environments.
#
#   bash scripts/run.sh <evo1|evo2|esm3|analysis> <script.py> [args...]
#
# Environments are the venvs created by envs/setup.sh (default location: ./venvs/<env>; override
# with VENV_ROOT). The script runs from the repository root, so every relative path in the configs
# (data/..., results/...) resolves against the repository.
#
#   evo1  Evo-1-8k-base. The pure-PyTorch attention block (envs/shims/evo1_mha_shim.py) replaces
#         flash-attn's MHA before StripedHyena is constructed.
#   evo2  Evo-2 7B. envs/shims/flash_attn_2_cuda.py provides the forward attention kernel through
#         PyTorch SDPA; training uses vortex's SDPA path (configs/evo2/evo2-7b-8k-sdpa.yml, installed
#         into the evo2 package by envs/setup.sh).
#   esm3  ESM3-open (esm 3.2.3).
#   analysis  CPU-only statistics (statsmodels, scikit-learn).
#
# Model weights are downloaded by the model packages into the Hugging Face cache (HF_HOME).
set -euo pipefail
ENV="${1:?usage: bash scripts/run.sh <evo1|evo2|esm3|analysis> <script.py> [args...]}"; shift
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${VENV_ROOT:-$REPO/venvs}/$ENV/bin/python"
[ -x "$PY" ] || { echo "environment '$ENV' not found at $PY (run: bash envs/setup.sh $ENV)" >&2; exit 2; }
cd "$REPO"
export PYTHONNOUSERSITE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "$ENV" in
  evo1)
    export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
    exec "$PY" "$REPO/envs/shims/run_with_shim.py" "$@" ;;
  evo2)
    # The flash_attn_2_cuda stub must shadow any installed flash-attn, as in the paper's runs.
    export PYTHONPATH="$REPO/envs/shims:$REPO${PYTHONPATH:+:$PYTHONPATH}"
    exec "$PY" "$@" ;;
  esm3|analysis)
    export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
    exec "$PY" "$@" ;;
  *) echo "unknown environment: $ENV" >&2; exit 2 ;;
esac
