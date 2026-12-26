#!/bin/bash
# Project training: fine-tune the shared detector and classifier on one project's labels.
# From the repo root: sbatch slurm/submit_project_finetune.sh <project> <run name> [project_finetune.py options]

#SBATCH --job-name=project_ft
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120GB
#SBATCH --time=12:00:00
#SBATCH --partition=hpg-b200
#SBATCH --output=/home/b.weinstein/logs/project_ft_%j.out
#SBATCH --error=/home/b.weinstein/logs/project_ft_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
uv run --no-sync python -u scripts/project_finetune.py "$@"
