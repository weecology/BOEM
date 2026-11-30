# Scale robustness: box size sensitivity and augmentation (draft 2026-11-30)

## Why
Gulf Feb 2026 zero-shot birds are 2-4x larger than validation (median 75 px vs 21 px UBFAI / 33 px BOEM C-cam).
21% of zero-shot GT is >128 px; validation has 1% (246 boxes) and training 1.4% (6.6k of 485k).
Current scale augmentation is `RandomAffine` scale 0.9-1.1 at p=0.3, which barely covers that range.
At the 0.4 score floor, DETR e12 matches DINOv3 e14 at every size up to 128 px. It finds >128 px birds
(86% at score >= 0.05) but scores them 0.1-0.3, so it misses them at any useful threshold.

## Done (CPU, existing predictions; scripts in session scratchpad detr_diag/ab.py)
**A. Recall at matched precision by GT size, IoU 0.3 vs 0.4.** Zero-shot, precision 85.4%:

| model | IoU 0.4 | IoU 0.3 | >128 px @0.4 | >128 px @0.3 |
|---|---|---|---|---|
| R50 c6ecec12@800 (prod) | 58.8 | 68.0 | 54.5 | 61.9 |
| R50 c6ecec12@1000 | 55.2 | 67.9 | 49.4 | 61.5 |
| DINOv3 e14 | 57.2 | 68.6 | 45.5 | 60.3 |
| DETR e12 | 46.7 | 59.8 | 19.8 | 26.5 |

- IoU 0.3 adds 9-13 points zero-shot for every model. Most of the gain is in 32-128 px birds with partial boxes (~0.57x size).
  The ranking is unchanged: DINOv3 and R50 tie, DETR is ~8 points behind. IoU 0.3 suits a detector whose job is to crop for the classifier.
- Validation at matched precision: DETR ties DINOv3 overall at 95% precision (80.8 vs 80.9) and leads at 97.5% (67.6 vs 60.0). The lead is all <16 px birds.
- **Reweighting validation to the zero-shot size mix predicts the zero-shot ranking**
  (95% precision, IoU 0.4: DETR 70.5, R50 80.4, DINOv3 81.5). Validation-loss checkpoint selection is dominated by small boxes.

**B. Size-dependent thresholds** (separate threshold above a predicted-size cut; fit on one flight, scored on the other).
For DETR, a lower threshold for large boxes buys +4-8 recall but loses 4-10 points of precision out-of-fold
(IoU 0.3, target 85.4%: single threshold 81.8% precision / 61.5% recall, cut at 64 px 72.2% / 66.1%). The two flights also want
different thresholds. DINOv3 and R50 gain <= 2 points. **There is no clean post-hoc fix**: DETR's low-score large boxes
sit among its false positives. The fix has to be in training (S1) or in the input scale (S0b).

## S0. Measure scale sensitivity of existing checkpoints (inference only)
- **S0a Zoom probe.** Build validation copies at zoom 0.67x, 1x, 1.5x, 2x, 3x. Zoom-in = centre crop of 1000/k px resized to 1000.
  Zoom-out = 1500 px windows from source frames resized to 1000. Keep a box if its centre is in the window, clipped to it.
  Score c6ecec12, e0cb9f95, DINOv3 e14 and DETR e12 at matched precision, IoU 0.3 and 0.4.
  Output: the **scale-sensitivity curve**, recall vs zoom; summary = recall(2x) / recall(1x).
  Caveat: upsampled birds are blurrier than birds that are really larger. That is why the real check is zero-shot by size bin.
- **S0b Inference downscale on zero-shot.** `threshold_sweep.py --patch-size {1250,1500,2000} --input-size 1000`
  (0.8x / 0.67x / 0.5x) for prod R50, DINOv3 and DETR; paired frame bootstrap vs c6ecec12@800.
  This needs no retraining, and production @800 already beats @1000 (a 0.8x downscale), which points the same way.
  Watch 16-32 px birds (7% of zero-shot), which shrink toward the small-object floor.
- **S0c DETR per epoch.** Zero-shot >128 px recall for 5b01a721 epochs 03/06/09/12/14. If it falls while val_loss improves,
  overfitting to the small-box prior is confirmed and val_loss is the wrong checkpoint monitor.

## S1. Augmentation arms (training)
Testbed: R50 @1000 (reference e0cb9f95, ~47 min/epoch x 30) and Deformable DETR (most size-fragile, ~97 min/epoch x 15 on 2 GPUs).
Same data, recipe and epochs as the reference runs; only the augmentation list changes (`scripts/USGS_backbone.py` `selected_augs`).

| arm | change | tests |
|---|---|---|
| S1-0 | current (affine 0.9-1.1, p 0.3) | baseline (existing runs) |
| S1-1 | + `RandomResizedCrop` size 1000, scale (0.11, 1.0), ratio 1, p 0.5 | zoom-in up to 3x |
| S1-2 | `RandomAffine` scale (0.5, 2.0), p 0.5 | symmetric zoom in/out |
| S1-3 | current augs + sample tiles with a >64 px box 4x | more large birds, same appearance |
| S1-4 | multi-scale input, random input size {800, 1000, 1333} per batch | scale via resize, not crop |

S1-3 versus S1-1 separates "has not seen enough large birds" from "has not seen birds at that scale".
Smoke test before launch: boxes cut by a crop are clipped or dropped, and no zero-area boxes reach the loss
(see the Gulf zero-area note). Also log a histogram of box sizes after augmentation for one epoch.

## Tracking (one row per checkpoint, in architecture_comparison/scale_tracking.csv)
- **Dose**: fraction of training boxes >64 px and >128 px *after augmentation* (from the logged histogram).
- **Response**: zero-shot recall >128 px and 64-128 px at matched precision (85.4%), IoU 0.3 and 0.4;
  zoom-probe retention recall(2x)/recall(1x); size-reweighted validation recall.
- **Cost**: validation <16 px and 16-32 px recall. Zooming in makes small birds rarer, so this is where any trade-off shows up.
- **Headline**: overall zero-shot recall at 85.4% vs the production gate (59.0 at IoU 0.4); IoU 0.3 reported alongside.
Plot dose vs response, and dose vs cost, across arms and epochs. That plot is the box-size/augmentation relation.

## Decisions for Ben
1. **Decided 2026-11-30: IoU 0.3 is the primary detection metric**, IoU 0.4 reported alongside.
2. **Decided 2026-11-30: run S0 first** (job 53559406, slurm/submit_scale_probe.sh).
3. **Decided 2026-11-30: keep val_loss / val_cls checkpoint selection in S1** (change only the augmentations). Size-reweighted validation recall is reported as a metric, not used to pick checkpoints.
