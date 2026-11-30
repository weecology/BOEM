#!/bin/bash
#SBATCH --job-name=BOEM_scale_probe
#SBATCH --account=ewhite
#SBATCH --array=0-16
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=06:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --output=/home/b.weinstein/logs/scale_probe_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/scale_probe_%A_%a.err
# Scale-robustness S0 (docs/scale_robustness_plan.md), inference only, IoU 0.3 primary.
#   0-3   S0a zoom probe (validation tiles shown 1/1.5/2/3x larger): R50 prod, R50@1000 retrain, DINOv3 e14, DETR e12
#   4-12  S0b zero-shot with larger patches resized to 1000 (0.8/0.67/0.5x): R50 prod, DINOv3 e14, DETR e12
#   13-16 S0c DETR zero-shot at epochs 03/06/09/14 (e12 already scored)
set -euo pipefail
cd /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/detector-architecture-comparison
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
PY=.venv/bin/python
CK=/blue/ewhite/b.weinstein/BOEM/training/checkpoints
OUT=/blue/ewhite/b.weinstein/BOEM/architecture_comparison/scale_probe
R50=$CK/c6ecec12e078416c9fe645c89bc418cf/epoch27-val_cls0.0867.ckpt
R50_1000=$CK/e0cb9f957c404690becdd370ab6938fb/epoch29-val_cls0.0799.ckpt
DINO=$CK/6fc49164bfa548d984f3af18f8352f2a/epoch14-val_cls0.0847.ckpt
DETR_DIR=$CK/5b01a721da604e5da5177ae248f61d20
DETR=$DETR_DIR/epoch12-val_loss0.4053.ckpt
ZOOM_CK=($R50 $R50_1000 $DINO $DETR); ZOOM_LB=(r50_prod r50_1000 dinov3_e14 detr_e12)
DS_CK=($R50 $DINO $DETR); DS_LB=(r50_prod dinov3_e14 detr_e12); PATCHES=(1250 1500 2000)
EPOCHS=(03 06 09 14)
sweep() {  # checkpoint label patch outdir
  mkdir -p $4
  $PY -u scripts/threshold_sweep.py --checkpoint $1 --label $2 --out $4/threshold_sweep_$2.json \
      --patch-size $3 --input-size 1000 --iou 0.3 --queue-sample 500 --batch-size 1 --workers 5
}
nvidia-smi -L
i=$SLURM_ARRAY_TASK_ID
if (( i < 4 )); then
  $PY -u scripts/zoom_probe.py ${ZOOM_CK[$i]} $OUT/zoom/${ZOOM_LB[$i]}
elif (( i < 13 )); then
  j=$(( (i - 4) / 3 )); p=${PATCHES[$(( (i - 4) % 3 ))]}
  sweep ${DS_CK[$j]} ${DS_LB[$j]}_p$p $p $OUT/downscale
else
  e=${EPOCHS[$(( i - 13 ))]}
  sweep $(ls $DETR_DIR/epoch$e-*.ckpt) detr_e$e 1000 $OUT/detr_epochs
fi
