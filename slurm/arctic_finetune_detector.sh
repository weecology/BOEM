#!/bin/bash
# Fine-tune production detector v1.1.0 (e2bc547c) on one Arctic arm's tiles; see scripts/arctic_finetune_detector.py.
# Usage: sbatch slurm/arctic_finetune_detector.sh <arm dir with train.csv/val.csv/tiles> <comet tag> [extra args]
#SBATCH --job-name=arctic_ft
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --time=06:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/arctic_ft_%j.out
#SBATCH --error=/home/b.weinstein/logs/arctic_ft_%j.err
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/arctic-bowhead
PYTHONPATH=. uv run python scripts/arctic_finetune_detector.py --data "$1" --tag "$2" "${@:3}"
