#!/bin/bash
#SBATCH --job-name=BOEM_small_obj_score
#SBATCH --account=ewhite
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/small_obj_score_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/small_obj_score_%A_%a.err
# Score epoch 14 of one small_objects arm (the arms' val_cls are not comparable, so no best-epoch pick).
# Same steps as submit_score_detector.sh: VALIDATION, density strata, training-tile fit, ZERO-SHOT.
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/retinanet-small-objects
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
PY=.venv/bin/python
NAMES=(anchors norm both anchors_birdinit)
ARM=${NAMES[$SLURM_ARRAY_TASK_ID]}
# Glob the checkpoint, not the run folder: non-zero DDP ranks leave an empty sibling folder.
CKPT=$(ls /blue/ewhite/b.weinstein/BOEM/training/checkpoints/small_objects/$ARM/*/epoch14-*.ckpt)
[ "$(wc -l <<< "$CKPT")" = 1 ]
STEM=${CKPT%.ckpt}
TRAIN0D=/blue/ewhite/b.weinstein/BOEM/dense_flock/phase0/0d_train_sample.csv
OUT=/blue/ewhite/b.weinstein/BOEM/architecture_comparison/small_objects/scores/$ARM
mkdir -p $OUT; echo "$CKPT" | tee $OUT/checkpoint.txt
$PY -u scripts/eval_detection_checkpoint.py $CKPT | tee $OUT/validation.txt
$PY scripts/density_strata.py $STEM.test_max_empty_0_25_predictions.csv --target-precision 0.97 | tee $OUT/validation_strata.txt
$PY -u scripts/eval_detection_checkpoint.py $CKPT $TRAIN0D | tee $OUT/train0d.txt
$PY scripts/density_strata.py $STEM.0d_train_sample_predictions.csv $TRAIN0D --target-precision 0.97 | tee $OUT/train0d_strata.txt
cp $STEM.*_predictions.csv $OUT/
$PY -u scripts/threshold_sweep.py --checkpoint $CKPT --label $ARM --out $OUT/threshold_sweep_$ARM.json \
    --queue-sample 2000 --batch-size 1 --workers 5
