#!/bin/bash
# Detection-only pass of one checkpoint over Arctic frames; see scripts/arctic_detect.py. Arguments pass through.
# Usage: sbatch --time=HH:00:00 slurm/arctic_detect.sh --ckpt CKPT --out DIR (--flight NAME | --frames CSV --name NAME)
#SBATCH --job-name=arctic_det
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/arctic_det_%j.out
#SBATCH --error=/home/b.weinstein/logs/arctic_det_%j.err
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/arctic-bowhead
PYTHONPATH=. uv run python scripts/arctic_detect.py "$@"
