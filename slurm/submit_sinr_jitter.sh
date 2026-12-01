#!/bin/bash
#SBATCH --job-name=sinr_jitter
#SBATCH --account=ewhite
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=6:00:00
#SBATCH --array=0-3
#SBATCH --output=/home/b.weinstein/logs/sinr_jitter_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/sinr_jitter_%A_%a.err
# Spatial coarsening of the BOEM+GBIF location encoder: Gaussian jitter (degrees) on every presence point.
JITTERS=(0 1 2.5 5)
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/species-geo-priors
.venv/bin/python -u scripts/geo_priors_sinr.py boem_gbif ${JITTERS[$SLURM_ARRAY_TASK_ID]}
