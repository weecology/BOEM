#!/bin/bash
# Arctic (NOAA 2025 bowhead) full zero-shot pass: one B200 job per flight dir under arctic/imagery, production v1.1.0
# under arctic_config. Cache floor 0.30 on all gates; the report is regenerated at the Arctic gate later with
# report_only=True (cache is reused because min_score.txt 0.30 <= the gate). No Label Studio upload (all n=0).
# cache_only=True: the job ends once .prediction_cache is written. HiPerGator cancels a GPU job at 0% utilization
# for 1 h (docs.rc.ufl.edu/scheduler/idle_gpu_policy); the CPU-only crop export and report after the cache ran past
# that and killed 55424021-23 and 55424049 after their caches were complete. Run the report as a CPU job.
# Not slurm/submit_all_flights.sh: its has_jpg uses `find -type f`, which skips the symlink dirs, and it logs
# throughput into the Gulf throughput.csv.
# Benchmarks 55422428/55422429: KAMERA 0.20 img/s and 42 GB peak (needs B200), Nikon 0.25 img/s and 19 GB, end-to-end.
#
# Usage: slurm/submit_arctic_zeroshot.sh [GLOB]   (default: all flights)
set -euo pipefail
ARCTIC=/blue/ewhite/b.weinstein/BOEM/arctic
REPO=/blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/arctic-bowhead

for dir in "$ARCTIC"/imagery/${1:-*}/; do
  flight=$(basename "$dir")
  n=$(find "$dir" -maxdepth 1 -type l | wc -l)
  hours=$(( n / 600 + 3 ))   # ~0.2 img/s = 720 img/h, plus margin
  mem=40GB; [[ $flight == *KAMERA* ]] && mem=80GB
  sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=arctic_zs
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=${mem}   # Nikon peak 19-24 GB (55422428, 55424024-27); KAMERA 42 GB (55422429), OOM at 40 (55424041-43)
#SBATCH --time=${hours}:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/arctic_zs_%j.out
#SBATCH --error=/home/b.weinstein/logs/arctic_zs_%j.err
ulimit -c 0
cd $REPO
t0=\$SECONDS
uv run python main.py --config-name arctic_config image_dir=${dir%/} \
  check_annotations=False active_learning.pool_limit=null predict.batch_size=1 predict.workers=7 debug=False \
  active_learning.n_images=0 active_testing.n_images=0 human_review.n=0 flythrough_video.enabled=False cache_only=True \
  predict.min_score=0.30 active_learning.min_detection_score=0.30 human_review.min_detection_score=0.30 active_testing.min_score=0.30
rc=\$?
echo "$flight,\$SLURM_JOB_ID,$n,\$(( SECONDS - t0 )),\$rc" >> $ARCTIC/zeroshot_throughput.csv
EOF
  sleep 1
done
