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
