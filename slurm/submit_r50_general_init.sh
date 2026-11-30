#!/bin/bash
#SBATCH --job-name=BOEM_r50_init
#SBATCH --account=ewhite
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120GB
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200
#SBATCH --output=/home/b.weinstein/logs/r50_init_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/r50_init_%A_%a.err
# R50 RetinaNet WITHOUT the deepforest-bird pretraining, so the architecture comparison is not confounded
# by bird-specific pretraining that DINOv3 (sat493m) and DETR (COCO) never had.
# Recipe = R50@1000 retrain e0cb9f95 (submit_detection_input1000.sh) with ONE change, the init:
#   0 = coco      torchvision COCO_V1 ResNet-50 + FPN, fresh RetinaNet heads (DeepForest's own default)
#   1 = imagenet  ImageNet ResNet-50 only, random FPN + heads
# Same split files (read as-is), same augmentations, native 1000 px, batch 64, lr 0.001, ReduceLROnPlateau,
# early stop 5, 30 epochs. SMOKE=N (sbatch --export=ALL,SMOKE=256): N tiles per split, 3 epochs.
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/detector-architecture-comparison
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
CROPS=/blue/ewhite/b.weinstein/BOEM/training/crops
INIT=(coco imagenet)
W=${INIT[$SLURM_ARRAY_TASK_ID]}
nvidia-smi -L
srun .venv/bin/python -u scripts/USGS_backbone.py \
    --architecture retinanet --weights $W \
    --batch_size 64 --workers 16 --lr 0.001 --early-stopping-patience 5 --input-size 1000 \
    --train-csv $CROPS/train_max_empty_0_10.csv --val-csv $CROPS/test_max_empty_0_25.csv \
    --exp-name r50_init_${W}_1000 ${SMOKE:+--smoke $SMOKE}
