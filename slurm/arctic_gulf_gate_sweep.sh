#!/bin/bash
# Gulf val gate sweep for several detector checkpoints; see scripts/arctic_gulf_gate_sweep.py.
# Usage: sbatch slurm/arctic_gulf_gate_sweep.sh OUT.csv NAME=CKPT [NAME=CKPT ...]
#SBATCH --job-name=arctic_sweep
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --time=02:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/arctic_sweep_%j.out
#SBATCH --error=/home/b.weinstein/logs/arctic_sweep_%j.err
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/arctic-bowhead
PYTHONPATH=. uv run python scripts/arctic_gulf_gate_sweep.py "$@"
