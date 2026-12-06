#!/bin/bash
#SBATCH --job-name=BOEM_small_obj
#SBATCH --account=ewhite
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus=2
#SBATCH --cpus-per-task=12
#SBATCH --mem=240GB
#SBATCH --time=36:00:00
#SBATCH --partition=hpg-b200
#SBATCH --output=/home/b.weinstein/logs/small_obj_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/small_obj_%A_%a.err
# Small-bird / flock arms on the DINOv3 sat493m RetinaNet. Recipe and data are submit_arch_phase1.sh arm 0
# (baseline 6fc49164, epoch 14) with only the listed flags added. SMOKE=N: N tiles per split, 3 epochs, scratch dir.
#   0 anchors = 16-256 px anchors   1 norm = loss normalised over the per-GPU batch   2 both
#   3 anchors_birdinit = arm 0 from the BOEM-clean general bird detector (54023561 epoch 05, lvd1689m), the init of
#     submit_arch_phase1.sh arm 4 (54157252). Added 2026-12-06; submit alone with --array=3.
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/retinanet-small-objects
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
CROPS=/blue/ewhite/b.weinstein/BOEM/training/crops
NAMES=(anchors norm both anchors_birdinit)
BIRD_INIT="--weights facebook/dinov3-vitl16-pretrain-lvd1689m --init-checkpoint /blue/ewhite/b.weinstein/bird_detector_retrain/scale_experiments/runs/B1_boem_clean/54023561/bird-05-0.645.ckpt"
FLAGS=("--small-anchors" "--batch-loss-norm" "--small-anchors --batch-loss-norm" "--small-anchors $BIRD_INIT")
ARM=${NAMES[$SLURM_ARRAY_TASK_ID]}
nvidia-smi -L
srun .venv/bin/python -u scripts/USGS_backbone.py \
  --train-csv $CROPS/train_max_empty_0_10.csv --val-csv $CROPS/test_max_empty_0_25.csv \
  --input-size 1000 --batch_size 16 --workers 10 --epochs 15 --cosine \
  --architecture retinanet_dinov3 --lr 0.02 --precision bf16-mixed --gradient-clip 1.0 \
  --checkpoint-root /blue/ewhite/b.weinstein/BOEM/training/checkpoints/small_objects/$ARM \
  --exp-name small_objects_$ARM ${FLAGS[$SLURM_ARRAY_TASK_ID]} ${SMOKE:+--smoke $SMOKE}
