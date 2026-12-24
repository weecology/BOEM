#!/bin/bash
# GPU stage of an ingest chunk (Label Studio upload with classifier pre-fill, detector + classifier training);
# submitted by `scripts/ingest.py next`. Usage: sbatch slurm/ingest_gpu.sh <script.py> <args...>
# Runs from the checkout that submitted it.
#SBATCH --job-name=ingest_gpu
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
#SBATCH --time=24:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/ingest_gpu_%j.out
#SBATCH --error=/home/b.weinstein/logs/ingest_gpu_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
script=$1; shift
PYTHONPATH=. uv run --no-sync python "$script" "$@"
