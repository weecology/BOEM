#!/bin/bash
#SBATCH --job-name=geo_probe
#SBATCH --account=ewhite
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=4:00:00
#SBATCH --output=/home/b.weinstein/logs/geo_probe_%j.out
#SBATCH --error=/home/b.weinstein/logs/geo_probe_%j.err
# Frigatebird location probe: three location encoders, then CPU scoring and maps.
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/species-geo-priors
.venv/bin/python -u scripts/geo_priors_probe.py
