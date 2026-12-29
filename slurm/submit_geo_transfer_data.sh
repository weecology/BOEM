#!/bin/bash
# E8: crops, locations and splits for the location-aware classifier experiments (GEO_TRANSFER_PLAN.md). CPU only.
#SBATCH --job-name=geo_data
#SBATCH --account=ewhite
#SBATCH --partition=hpg-default
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=3:00:00
#SBATCH --output=/home/b.weinstein/logs/geo_data_%j.out
#SBATCH --error=/home/b.weinstein/logs/geo_data_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
/blue/ewhite/b.weinstein/src/BOEM/.venv/bin/python -u scripts/geo_transfer_data.py
