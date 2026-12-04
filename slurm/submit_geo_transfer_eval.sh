#!/bin/bash
#SBATCH --job-name=geo_transfer_eval
#SBATCH --account=ewhite
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
#SBATCH --time=2:00:00
#SBATCH --output=/home/b.weinstein/logs/geo_transfer_eval_%j.out
#SBATCH --error=/home/b.weinstein/logs/geo_transfer_eval_%j.err
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/species-geo-priors
.venv/bin/python -u scripts/geo_priors_transfer_eval.py
