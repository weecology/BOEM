# Location-aware classifier across regions: experiments E8–E11

Branch `geo-classifier-transfer` (from `main` 4123a5e, 2026-12-29), worktree `.claude/worktrees/geo-classifier-transfer`.
Continues E0–E7 in `SPECIES_GEO_PRIORS_PLAN.md` on branch `species-geo-priors`. Data and outputs: `/blue/ewhite/b.weinstein/BOEM/geo_transfer/`.

**Questions.** (1) Does one classifier for the Atlantic, Gulf and Arctic get better when it knows where and when a photo was taken?
(2) How few local labels move a classifier to a new place, and does location reduce that number?

## Status: read this first

See the ledger (`JOB_LEDGER.md`, main checkout, session boem-d6) for jobs.

- **E8–E11 done 2026-12-29, nothing running.** Results at the bottom. Next step is Ben's call: a prior that cannot override the image
  (cap or per-species normalisation), judged on the Arctic flock and the Gulf together; and Arctic labels.

## Decisions (Ben, 2026-12-29)

- Plan approved, submit the experiments.
- NOAA's expert Arctic labels are added later. Until then E11 is a zero-shot check plus one "all Arctic labels" point, not a curve.
- The location model is a `CropModel` subclass in this repo (`src/geo_classifier.py`). No change to DeepForest until the best way forward is clear.
- Still open: whether the next Arctic labelling round should favour species variety.
- From before (2026-11-26): no prior goes into the production pipeline.

## Design

| Arm | Location and date |
|---|---|
| A `none` | not used |
| B | arm A plus a prior after prediction: encoder on GBIF + the model's own training crops; weight tuned on Atlantic days no model trains on |
| C `learned` | encoder trained with the image model, from our labels only |
| D `pretrained` | GBIF-only encoder, frozen; its species head is trained with the image model |

- Logits = image + log sigmoid(species head(encoder(lat, lon, day))). Location is hidden for half of the training crops, so C and D also
  work without it. Training locations get 0.25° of noise (New York Bight 0.5°) so they cannot act as a flight ID.
- **E9** 3 folds by survey day over all regions; every Atlantic and Gulf box is tested once, by a model that never saw its day. Each model is also scored
  with the location hidden and with the location of a crop from another day. Single-region image models for comparison.
- **E10** targets, each with its neighbours in place or season removed from the source model:
  MidAtlantic (new place; New York Bight removed too), winter (northern Atlantic Jan–Feb; all Atlantic Jan–Feb removed), Gulf (both at once),
  Arctic. Adapt on 1, 2, 4, 8 flights of one half of the days, test on the other; 3 flight orders x 2 halves. `full` fine-tunes everything,
  `head` only the last image layer and the species head. Both replay up to 100 source crops per class.
- **E11** Arctic: zero-shot from the source model, then with all 3 labelled training flights. Holdout flights (fl102, 207, 210) are never trained on.
- Main score: species average on held-out days, per region, classes with ≥10 boxes; intervals from resampling flights.
- Decide for D over B only if it is clearly better; call transfer "faster" only if the same accuracy needs fewer local flights.

**Changes from the plan Ben approved:** three day-folds with one seed each replace three seeds on one split. Same number of runs, and every
labelled box gets tested, which matters for the Gulf (9 survey days).

## Limits known in advance

- GulfEast is July only and GulfWest Dec/Feb only, so place and season cannot be separated there.
- The non-Gulf crops are the class-capped training pool of 0139af8c, so accuracies are not survey accuracies.
- New York Bight has no coordinates: all its crops sit at an assumed 40.0 N, 72.6 W. 504 undated ones are dropped.
- Arctic Test: 295 boxes, 264 of them one flock labelled "Aves"; 18 belugas in 6 frames. No bowhead labels.
- Location cannot fix ice false positives. All scores here are on human-verified animals.
- NEAQ (14 boxes, no locations) and the December Shearwater review labels are not included.

- One very large day dominates MidAtlantic (3,240 crops, nearly all snow geese), so its scores say little about the region.

## Results (2026-12-29)

Jobs: 57527072–74 (encoder, recipe; the pilot fold in `pilot_v1/` is superseded), 57531889 (data), 57531890 (E9), 57537515 (E9 seeds 1–2),
57531891 (source models), 57531892 (adaptation). Tables: `geo_transfer/results/`. B1 = arm B with the prior's weight fixed at 1. It was added after
seeing that the tuned weight swings between 0 and 2, so read B1 as slightly favoured; the tuned B is the pre-planned number.

**Recipe.** Batch 64, 20 epochs, crops on the GPU: ~5 min per model against 2.5 h, validation 0.794 vs 0.763, zero-shot Gulf without the gull flock
0.438 vs 0.335 (E6). No frames, flights or pixels shared. The old frame-level validation shares every day with training; on unseen days
accuracy is 53% over all regions.

**E9.** Species average (%), unseen days, mean of 3 seeds; difference from image-only with 95% interval over flights:

| | A image | B tuned | B1 | C labels only | D GBIF, joint | single region (1 seed) |
|---|---|---|---|---|---|---|
| All regions (71 species) | 36.1 | +0.9 (0.1, 1.4) | +1.7 (0.6, 2.3) | +0.4 (-0.3, 1.2) | +0.8 (0.2, 1.9) | -3.2 (-5.0, -1.9) |
| Gulf (16 species) | 42.0 | +2.3 (0.7, 3.7) | +4.2 (1.7, 6.2) | +2.7 (0.3, 5.0) | +4.7 (1.9, 7.1) | +1.3 (-9.0, 5.7) |

- D vs B1: +0.5 (-1.1, 2.1) in the Gulf, -0.8 (-1.4, 0.5) overall. By the rule set in advance, D is not clearly better: keep the prior after prediction.
- The wrong place costs 5 points (B1) and 2 (D): the location is used as a location.
- One model for all regions beats single-region models overall; in the Gulf they are level on species, and the Gulf-only model has the higher box accuracy (70 vs 60).
- Seed 0 alone had D 7 points up in the Gulf; three seeds say 4.7.

**E10.** Species average on the other half's days, full fine-tune, mean of 2 halves x 3 flight orders (one source seed):

| Local flights | Gulf A | Gulf B1 | Gulf D | Winter A | Winter B1 | Winter D | MidAtl. A | MidAtl. B1 | MidAtl. D |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 29.8 | 37.1 | 35.6 | 24.1 | 28.1 | 25.8 | 32.2 | 34.0 | 34.8 |
| 1 | 30.9 | 37.0 | 36.7 | 27.5 | 30.8 | 29.4 | 31.9 | 34.7 | 34.3 |
| 2 | 34.5 | 39.5 | 41.3 | 30.3 | 33.2 | 32.2 | 33.1 | 35.2 | 34.7 |
| 4 | 36.9 | 42.6 | 44.2 | 35.4 | 38.3 | 36.1 | 32.2 | 36.6 | 34.5 |
| 8 | 40.1 | 46.6 | 47.6 | 39.5 | 41.7 | 40.6 | - | - | - |

- Gulf: location with no local labels equals image-only with 4 flights (~500 boxes); with 2 flights it about equals image-only with 8. Every one of
  the 6 half x order runs gains at every budget. Winter: worth about 1 flight. MidAtlantic: local flights do not help, location adds 2-4.
- The gain does not grow when labels are scarce; it adds to local labels (as in E6).
- Updating only the last layer is better than full fine-tuning in the Gulf (A 45.2, B1 48.1, D 51.0 at 8 flights) and level or slightly worse elsewhere.
- With replay, adapting to the Gulf costs the original regions nothing (45.6 -> 46.7); winter costs about 3 points.

**E11 Arctic Test.** Zero-shot, belugas are mostly called bottlenose dolphin (11 of 18; 18 of 18 with D): right group, no beluga class. After
training on the Arctic labels, 16-17 of 18 belugas are right with the image alone, and location adds nothing.
**Location is harmful here:** one flock of 264 birds is called beluga 0 times by the image model and 244-260 times with the prior at weight 1 (D: 124-261).
Few Arctic species are among the classes, so the prior pushes unclear objects onto beluga. Updating only the last layer of D gives 9-44.
