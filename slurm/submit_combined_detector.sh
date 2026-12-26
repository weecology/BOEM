#!/bin/bash
# Combined training, step 2: a new general detector from every project's labels, backbone included.
# A manual reset, not part of the active learning loop. Run slurm/submit_prepare_annotations.sh first.
# From the repo root: sbatch slurm/submit_combined_detector.sh [USGS_backbone.py options, e.g. --smoke 64]

#SBATCH --job-name=combined_det
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus=2
#SBATCH --cpus-per-task=12
#SBATCH --mem=240GB
#SBATCH --time=36:00:00
#SBATCH --partition=hpg-b200
#SBATCH --output=/home/b.weinstein/logs/combined_det_%j.out
#SBATCH --error=/home/b.weinstein/logs/combined_det_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
# Logs to a local zip, because the Comet API key is rejected. Upload later with `comet upload <zip>`.
export COMET_START_ONLINE=0 COMET_OFFLINE_DIRECTORY=/blue/ewhite/b.weinstein/BOEM/training/comet_offline
mkdir -p $COMET_OFFLINE_DIRECTORY
srun uv run --no-sync python -u scripts/USGS_backbone.py "$@"
