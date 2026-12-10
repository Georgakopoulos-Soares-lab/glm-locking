#!/usr/bin/env bash
# SLURM array wrapper: one array task = one line of a stage manifest, on one GPU.
#
#   N=$(python pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --count)
#   sbatch --array=0-$((N-1)) pipelines/slurm_array.sh pipelines/manifests/02_finetune.tsv
#
# Submit a stage only after the stages it depends on have finished (or chain them with
# sbatch --dependency=afterok:<jobid>). Adjust the resource lines to your cluster.
#SBATCH --job-name=glm-locking
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
python3 pipelines/run_stage.py "$1" --index "${SLURM_ARRAY_TASK_ID:?run as a SLURM array}"
