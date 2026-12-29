# Location-aware classifier across regions: experiments E8–E11

Branch `geo-classifier-transfer` (from `main` 4123a5e, 2026-12-29), worktree `.claude/worktrees/geo-classifier-transfer`.
Continues E0–E7 in `SPECIES_GEO_PRIORS_PLAN.md` on branch `species-geo-priors`. Data and outputs: `/blue/ewhite/b.weinstein/BOEM/geo_transfer/`.

**Questions.** (1) Does one classifier for the Atlantic, Gulf and Arctic get better when it knows where and when a photo was taken?
(2) How few local labels move a classifier to a new place, and does location reduce that number?

## Status: read this first

See the ledger (`JOB_LEDGER.md`, main checkout, session boem-d6) for jobs.

- E8 data build: running. Then: encoder + recipe check, E9 pilot (fold 0), E9 folds 1–2 and single-region models, E10, scoring.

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

## Results
