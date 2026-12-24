#!/bin/bash
# Detection-only pass over one folder of an ingest chunk; submitted by `scripts/ingest.py next`. Arguments pass through
# to scripts/survey_detect.py. Runs from the checkout that submitted it.
#SBATCH --job-name=ingest_det
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
#SBATCH --time=24:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/ingest_det_%j.out
#SBATCH --error=/home/b.weinstein/logs/ingest_det_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PYTHONPATH=. uv run --no-sync python scripts/survey_detect.py "$@"
