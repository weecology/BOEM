#!/bin/bash
#SBATCH --job-name=BOEM_small_obj_sum
#SBATCH --account=ewhite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=03:00:00
#SBATCH --output=/home/b.weinstein/logs/small_obj_sum_%j.out
#SBATCH --error=/home/b.weinstein/logs/small_obj_sum_%j.err
# Each scored arm vs the satellite DINOv3 baseline (6fc49164 epoch 14); production R50 is zero-shot context.
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/retinanet-small-objects
A=/blue/ewhite/b.weinstein/BOEM/architecture_comparison
# BASELINE=birdclean: the general-bird-init DINOv3 (54157252 epoch 10), the reference for anchors_birdinit.
if [ "${BASELINE-sat}" = birdclean ]; then
  BASE=$A/scores/dinov3_birdclean_e10
  ZS=(baseline=$BASE/threshold_sweep_dinov3_birdclean_e10_labelled_boxes.csv)
  VAL=(baseline=$BASE/epoch10-val_cls0.0661.test_max_empty_0_25_predictions.csv)
else
  BASE=$A/scores/dinov3_e14
  ZS=(baseline=$BASE/threshold_sweep_dinov3_e14_labelled_boxes.csv)
  VAL=(baseline=$BASE/epoch14-val_cls0.0847.test_max_empty_0_25_predictions.csv)
fi
for ARM in ${ARMS-anchors norm both}; do
  D=$A/small_objects/scores/$ARM
  [ -f $D/threshold_sweep_${ARM}_labelled_boxes.csv ] || { echo "MISSING $ARM"; continue; }
  ZS+=($ARM=$D/threshold_sweep_${ARM}_labelled_boxes.csv)
  VAL+=($ARM=$(ls $D/*.test_max_empty_0_25_predictions.csv))
done
ZS+=(r50_prod=/blue/ewhite/b.weinstein/BOEM/yolo26_comparison/threshold_sweep_c6ecec12_e27_labelled_boxes.csv)
mkdir -p $A/small_objects
.venv/bin/python scripts/size_taxon_recall.py --zs "${ZS[@]}" --val "${VAL[@]}" --out $A/small_objects/${OUT_NAME:-summary}
