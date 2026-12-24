#!/bin/bash
# CPU stage of an ingest chunk (Globus transfer, Label Studio upload); submitted by `scripts/ingest.py next`.
# Usage: sbatch slurm/ingest_cpu.sh <survey> <transfer|upload> --chunk <id>. Runs from the checkout that submitted it.
#SBATCH --job-name=ingest_cpu
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
#SBATCH --time=48:00:00
#SBATCH --output=/home/b.weinstein/logs/ingest_cpu_%j.out
#SBATCH --error=/home/b.weinstein/logs/ingest_cpu_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load globus/3.18.0
survey=$1; shift
PYTHONPATH=. uv run --no-sync python scripts/ingest.py --survey "$survey" "$@"
