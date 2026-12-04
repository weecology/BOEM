#!/bin/bash
#SBATCH --job-name=geo_transfer
#SBATCH --account=ewhite
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=50GB
#SBATCH --time=8:00:00
#SBATCH --output=/home/b.weinstein/logs/geo_transfer_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/geo_transfer_%A_%a.err
# Atlantic -> Gulf transfer, one classifier per task (0-8). Optional argument: epochs (a smoke test uses 1).
ulimit -c 0
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/species-geo-priors
srun .venv/bin/python -u scripts/geo_priors_transfer_train.py $SLURM_ARRAY_TASK_ID "$@"
