#!/bin/bash
# Location-aware classifier experiments (GEO_TRANSFER_PLAN.md): sbatch --array=<tasks> slurm/submit_geo_transfer_train.sh <stage>
#SBATCH --job-name=geo_transfer
#SBATCH --account=ewhite
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=6:00:00
#SBATCH --output=/home/b.weinstein/logs/geo_transfer_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/geo_transfer_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
/blue/ewhite/b.weinstein/src/BOEM/.venv/bin/python -u scripts/geo_transfer_train.py "$1" "$SLURM_ARRAY_TASK_ID"
