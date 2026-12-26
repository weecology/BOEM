#!/bin/bash
#SBATCH --job-name=BOEM_USGS   # Job name
#SBATCH --mail-type=END               # Mail events
#SBATCH --mail-user=benweinstein2010@gmail.com  # Where to send mail
#SBATCH --account=ewhite
#SBATCH --nodes=1                 # Number of MPI ran
#SBATCH --cpus-per-task=5
#SBATCH --mem=50GB
#SBATCH --time=12:00:00       #Time limit hrs:min:sec
#SBATCH --output=/home/b.weinstein/logs/classification_BOEM%j.out   # Standard output and error log
#SBATCH --error=/home/b.weinstein/logs/classification_BOEM%j.err
#SBATCH --ntasks-per-node=1
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1

ulimit -c 0


# prepare_USGS already run separately
# uv run python -u scripts/prepare_USGS.py

export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0
export NCCL_DEBUG=INFO

# Logs to a local zip, because the Comet API key is rejected. Upload later with `comet upload <zip>`.
export COMET_START_ONLINE=0 COMET_OFFLINE_DIRECTORY=/blue/ewhite/b.weinstein/BOEM/training/comet_offline
mkdir -p $COMET_OFFLINE_DIRECTORY

# Isolated env: classification needs the claude/friendly-beaver DeepForest branch (PR #1334, metadata_csv),
# while detection trains against the shared .venv (tmp/hpc-balanced-empty-frames). Keep them separate so
# this job's uv sync does not mutate the detection job's environment.
export UV_PROJECT_ENVIRONMENT=/blue/ewhite/b.weinstein/src/BOEM/.venv-classification
# use_metadata=False for this round: metadata is not needed and the lookup adds
# no value while several recent flights (neaq/BRI) have no capture metadata at all.
uv run python -u /blue/ewhite/b.weinstein/src/BOEM/scripts/USGS_classification.py \
    classification_model.use_metadata=False