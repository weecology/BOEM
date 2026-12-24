#!/bin/bash
# Stage a batch of a project's frames (CPU job; Globus transfer when the source is Globus), then run the pipeline
# on it (GPU job, afterok). The pipeline applies the project's retention after prediction.
# Usage (from the repo root): slurm/run_batch.sh <project> <folder> [n] [extra main.py overrides...]
set -euo pipefail
project=$1; folder=$2; n=${3:-}; shift $(( $# < 3 ? $# : 3 ))
batch=$(date +%Y%m%d_%H%M%S)
root=$(uv run --no-sync python -c "from hydra import compose, initialize_config_dir; import os
with initialize_config_dir(config_dir=os.path.abspath('boem_conf'), version_base=None): print(compose(config_name='boem_config', overrides=['project=$project']).project.root)" 2>/dev/null | tail -1)
record=$root/batches/$batch.txt
stage=$(sbatch --parsable --job-name=stage_$project --account=ewhite --cpus-per-task=2 --mem=8GB --time=48:00:00 \
  --output=$HOME/logs/stage_%j.out --error=$HOME/logs/stage_%j.err \
  --wrap="cd $PWD && module load globus/3.18.0 && uv run --no-sync python scripts/stage_batch.py $project '$folder' ${n:+--n $n} --batch $batch")
run=$(sbatch --parsable --dependency=afterok:$stage --job-name=run_$project --account=ewhite --partition=hpg-b200 --gpus=1 \
  --cpus-per-task=8 --mem=80GB --time=24:00:00 --output=$HOME/logs/run_%j.out --error=$HOME/logs/run_%j.err \
  --wrap="cd $PWD && uv run --no-sync python main.py project=$project image_dir=\$(cat $record) active_learning.pool_limit=null $*")
echo "batch $batch: stage $stage -> run $run (image_dir recorded in $record)"
