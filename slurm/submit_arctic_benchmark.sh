#!/bin/bash
# Arctic (NOAA 2025 bowhead) zero-shot benchmark: N random frames from each given flight, run through the
# production pipeline under arctic_config, on one B200 each. Measures img/s and peak memory per camera
# before the full array, and gives a first look at score distributions and whale pixel size.
#
# Usage: slurm/submit_arctic_benchmark.sh N FLIGHT [FLIGHT ...]
#   FLIGHT is a dir name under /blue/ewhite/b.weinstein/BOEM/arctic/imagery (from scripts/arctic_manifest.py).
#
# Frames are symlinked into arctic/benchmark/bench_<flight>, so the benchmark's .prediction_cache and crops
# never mix with the full-flight run. report.enabled=False: the bench_ name has no metadata CSV.
# Score floor 0.30 on all gates (cache floor; the Arctic gate is re-derived on the test set, see plan).
# The three n=0 gates keep every Label Studio project untouched.
set -euo pipefail
N=$1; shift
ARCTIC=/blue/ewhite/b.weinstein/BOEM/arctic
REPO=/blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/arctic-bowhead

for flight in "$@"; do
  bench="$ARCTIC/benchmark/bench_${flight}"
  mkdir -p "$bench"
  find "$ARCTIC/imagery/$flight" -maxdepth 1 -type l | shuf -n "$N" --random-source=<(yes) |
    while read -r l; do ln -sfn "$(readlink "$l")" "$bench/$(basename "$l")"; done

  sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=arctic_bench
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120GB
#SBATCH --time=06:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/arctic_bench_%j.out
#SBATCH --error=/home/b.weinstein/logs/arctic_bench_%j.err
ulimit -c 0
cd $REPO
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > $bench/gpu_mem_\$SLURM_JOB_ID.txt &
t0=\$SECONDS
uv run python main.py --config-name arctic_config image_dir=$bench \
  check_annotations=False active_learning.pool_limit=null predict.batch_size=1 predict.workers=7 debug=False \
  active_learning.n_images=0 active_testing.n_images=0 human_review.n=0 \
  flythrough_video.enabled=False report.enabled=False \
  predict.min_score=0.30 active_learning.min_detection_score=0.30 human_review.min_detection_score=0.30 active_testing.min_score=0.30
rc=\$?
s=\$(( SECONDS - t0 ))
echo "$flight,\$SLURM_JOB_ID,$N,\$s,\$(awk "BEGIN{print $N/\$s}"),\$(sort -n $bench/gpu_mem_\$SLURM_JOB_ID.txt | tail -1),\$rc" >> $ARCTIC/benchmark/throughput.csv
EOF
done
