#!/bin/bash
#SBATCH --job-name=BOEM_review_load
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --time=6:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/review_load_%j.out
#SBATCH --error=/home/b.weinstein/logs/review_load_%j.err
# Reviewer workload vs detection threshold for one or more detector checkpoints, on 5,000
# random July 2026 frames (seed 0). The second half of re-deriving the detection gates when
# detection_model.checkpoint changes; the first is submit_threshold_sweep.sh (zero-shot holdout).
#   sbatch slurm/submit_review_load.sh <detector.ckpt> [<detector.ckpt> ...]
# BOEM_DIR overrides the checkout the job runs from (e.g. a worktree).
set -euo pipefail
cd "${BOEM_DIR:-/blue/ewhite/b.weinstein/src/BOEM}"
uv run python -u scripts/review_load_by_threshold.py "$@"
