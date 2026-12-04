#!/bin/bash
#SBATCH --job-name=geo_transfer_prior
#SBATCH --account=ewhite
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=8:00:00
#SBATCH --output=/home/b.weinstein/logs/geo_transfer_prior_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/geo_transfer_prior_%A_%a.err
# Location encoders matching each transfer run (0-8) and the weight-tuning encoders (9).
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/species-geo-priors
.venv/bin/python -u scripts/geo_priors_transfer_prior.py $SLURM_ARRAY_TASK_ID
