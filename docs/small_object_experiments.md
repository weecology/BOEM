# Small-bird and flock recall: DINOv3 RetinaNet arms

Submitted 2026-12-04 (Ben). Question: can small-bird and flock recall rise without more false positives?

Baseline: DINOv3 sat493m `6fc49164` epoch 14 (`submit_arch_phase1.sh` arm 0). Same data, recipe and schedule in every arm.

| arm | change | why |
|---|---|---|
| anchors | anchors 16-256 px (was 32-256), plus a stride-128 level | 16-32 px birds are 41% of boxes but 13% of positive anchors; 43% with 16 px anchors |
| norm | loss divided by the positives in the per-GPU batch, not per tile | torchvision gives a bird in a 50-bird tile about 1/50 the weight of a lone bird |
| both | both | interaction |

Compare epoch 14 with epoch 14: the arms' validation losses are on different scales.

**Pass:** validation recall at 95% precision (IoU 0.3 primary) rises beyond the bootstrap CI for birds < 32 px or tiles with
> 10 birds, and none of these get worse: 32-64 px recall (small anchors cut its positives from ~29 to ~8 per bird), false boxes on
empty tiles, zero-shot recall overall, zero-shot recall > 128 px.

Limits: one seed per arm; no independent dense-flock set, so a flock gain is validation only. A winner is repeated from the
general bird detector (`54023561/bird-05-0.645.ckpt`) before any promotion.

Chain: `slurm/submit_small_objects.sh` -> `slurm/score_small_objects.sh` (aftercorr) -> `slurm/summarize_small_objects.sh` (afterany).

## Zero-shot operating points vs production (2026-12-06)

`scripts/zero_shot_operating_points.py`, pinned holdout (648 frames, 1,229 GT, IoU 0.3). The 23 "empty" frames are frames whose
only annotations are 50 human-marked FalsePositive objects (hard negatives, not random water), so empty-frame accuracy is n=23.
Precision here counts all 648 frames; `summary.txt`'s 0.854 gate counts only frames with GT, so its thresholds differ.

| model @ score | recall % | precision % | false boxes | false boxes on empty frames | empty-frame acc % |
|---|---|---|---|---|---|
| prod c6ecec12 @0.60 (live) | 66.2 | 88.5 | 106 | 11 | 60.9 |
| anchors @0.52 (prod's precision) | 68.8 | 88.5 | 110 | 10 | 69.6 |
| prod @0.70 | 63.9 | 91.3 | 75 | 5 | 82.6 |
| anchors @0.58 (prod@0.70's false boxes) | 65.6 | 91.5 | 75 | 4 | 87.0 |
| anchors @0.60 (prod's live cut, unchanged) | 64.8 | 92.4 | 66 | 3 | 87.0 |

At matched precision anchors gains ~2-3 recall points with equal false boxes and no worse empty frames. The "more false boxes"
signal is VALIDATION only and vs the DINOv3 baseline, not production (6.8 -> 8.7 per 1000 empty tiles at 95% precision).
No bootstrap on these rows; empty-frame differences are 1-2 frames.

## Arm 3: anchors from the general bird detector (submitted 2026-12-06)

Ben: combine 16 px anchors with the BOEM-clean general bird detector init (54023561 epoch 05, lvd1689m), the init of
dinov3_birdclean_e10 (54157252). Jobs smoke 54434686 -> train 54434687 -> score 54434688 -> summary 54434689
(`BASELINE=birdclean ARMS="anchors anchors_birdinit" OUT_NAME=summary_birdinit`). Reference numbers to beat (birdclean e10):
zero-shot 71.7 @0.854 IoU 0.3, validation 92.8 @0.95 IoU 0.3, 0.49% empty tiles with a box at P0.95.
Next: read `/blue/ewhite/b.weinstein/BOEM/architecture_comparison/small_objects/summary_birdinit.txt`; if it wins, re-derive the score cut on survey imagery.
