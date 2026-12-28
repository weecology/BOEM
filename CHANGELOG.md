# Changelog

This project follows [Semantic Versioning](https://semver.org/). Because the pipeline is driven by
Hydra configs and trained checkpoints, a **MAJOR** bump means a config key, output schema, or
default-checkpoint change that breaks existing runs; **MINOR** adds capability without breaking them;
**PATCH** is fixes only. Job-level history lives in `JOB_LEDGER.md`.

## Unreleased

- One taxonomy for every project, `transformed_taxonomy.json`: the Gulf tree plus the Arctic taxa. It is both the
  Label Studio dropdown and the H-CAST family/genus/species source. Removed `taxonomy.json`, `arctic_taxonomy.json`,
  `scripts/arctic_taxonomy.py` and the `annotation.label_studio.taxonomy_url` key.
- Quick species buttons in Label Studio on keys 3-9, chosen for every upload: `annotation.label_studio.quick_species`
  first, then the commonest species in the batch's predictions and in recent annotations. A quick species overrides
  the dropdown. New Label Studio projects get the buttons; existing ones need their labeling config updated once.

**Prediction**
- The classifier predicts on square crops, as it was trained. DeepForest stretched each box to a square instead, which cost
  1.7 points of species accuracy on the Gulf validation boxes (78.1 to 76.4%). Temperatures and review cutoffs are unchanged.
  Caches written before this are out of date: the next full run of a flight rescores its cached detections, and
  `report_only=True` stops until then.

**Combined training** (the manual reset that makes a new general detector)
- `scripts/prepare_USGS.py` builds the training set from every project in `boem_conf/project/`, not only Gulf. It
  reports how many labelled frames of each project were used, and keeps the previous split files.
- `project.holdout_flights` names each project's held-out flights; they replace `--zero-shot-flights`.
- Frames downloaded more than once are tiled from the newest download, so boxes an annotator removed no longer train.
- `scripts/USGS_backbone.py` is now the recipe of the production detector (DINOv3 ViT-L, 16 px anchors), submitted with
  `slurm/submit_combined_detector.sh`. The ResNet-50 recipe and `submit_USGS_detection_combined.sh` are removed.
- `scripts/USGS_classification.py` trains on NEAQ frames again. They were excluded when a scale difference made the
  classifier call *Delphinus delphis* humpbacks; check that pair with `scripts/classifier_confusion.py` before promoting.
- Both training jobs log to Comet offline and can be uploaded later with `comet upload`.
- Fixed: tiling a frame with both empty and labelled tiles raised a type error in `process_image`.

**Project training** (one actively learned project)
- Arctic uses its own classifier, `models/round_1/classifier.ckpt` with temperature 2.6; the detector stays shared. On held-out
  Test boxes, belugas named correctly go from 0 to 13 of 18. The next run of each flight rescores its cached detections.
- `scripts/project_finetune.py`, submitted with `slurm/submit_project_finetune.sh <project> <run>`, fine-tunes the shared
  detector and classifier on a project's Train and Review labels and scores both on its Test frames and on Gulf data.
  New species become classes, and the calibration temperature is refit.

**Frame selection**
- Test frames are drawn from every unannotated frame of a flight before detection. They came only from frames with a
  detection, which left out the animals the detector missed and overstated recall. The draw is kept in
  `<image_dir>/.test_frames.json`: those frames stay out of Train and Review and `delete_empties` keeps them.
- `active_testing.n_images` is 25 per flight (was 1), since most random frames are empty.
- Train targets are set per project (`active_learning.taxonomy_aliases`): any seal for Arctic, any whale for NEAQ.

## 1.2.0 - 2026-12-24

Existing Gulf runs are unchanged: their resolved config is identical to 1.1.0. No models changed.

**Projects**
- Each survey is a project, `boem_conf/project/<name>.yaml`, chosen with `project=<name>`: `gulf` (default),
  `arctic` (replaces `arctic_config.yaml`; use `project=arctic`) and `neaq`. Every path a project writes is under
  its `project.root`, which `tests/test_project_configs.py` checks (#46). Arctic (NOAA 2025 bowhead) support: taxonomy, manifest, `cache_only` and H-CAST decode fixes (#44).
- Frames come from disk or Globus through one path (`src/sources.py`): list, choose a folder, n frames or all,
  then stage them as one folder. Globus frames are transferred only after they are chosen, and
  `<root>/ledger.csv` keeps any frame from being pulled twice. `scripts/stage_batch.py` and
  `slurm/run_batch.sh` run a batch. This replaces the separate batched-ingest loop (#48).
- `project.retention: delete_empties` deletes frames with no box at the gate after prediction, writing a manifest
  first and keeping annotated frames and an audit sample. It refuses unless the new
  `.prediction_cache/predicted_frames.txt` shows every frame was predicted.
- Every project has three Label Studio projects, `<project.label_studio> - Train`, `- Test` (active testing's
  held-out set, the `validation` instance) and `- Review`, with CSVs under `<root>/annotations/`. Gulf's become
  `Gulf - Train/Test/Review`; the live projects are renamed on the server at release so tasks carry over. The
  `dolphin_review` instance is retired. The label scripts take `--project` (#50).

**Cleanup**
- 58 one-off scripts, `src/data_ingestion.py`, `src/propagate.py` and the NEAQ and seal submit scripts removed (#47).
- README rewritten for projects, sources, labels, models and the remaining scripts.

## 1.1.0 - 2026-12-07

No config keys or output schemas changed. Existing runs pick up the new models from `boem_conf/`, and
cached flight predictions are re-predicted automatically because the caches are stamped with the detector,
score floor, classifier, temperature and H-CAST checkpoint.

**Default models** (see `boem_conf/`)
- Detector: DINOv3 ViT-L RetinaNet with 16 px anchors, initialised from the BOEM-clean general bird
  detector (`small_objects/anchors_birdinit/e2bc547c/epoch14`, #40). Zero-shot holdout (IoU 0.3) at the
  new gate: 67.0% box recall / 90.3% precision, vs 66.2 / 88.5 for the previous production detector
  (c6ecec12 @0.60). In validation against the DINOv3 baseline without small anchors, the clearest
  gain is on birds under 16 px (+2.9 points at 95% precision).
- Detection gates (`predict.min_score` and the three dependent gates): 0.65, derived for this checkpoint
  from the zero-shot holdout and a 5,000-frame July-survey review-load sweep.
- Flat classifier: `0139af8c` (73 classes). Ambiguous "A/B" labels are dropped instead of becoming
  `Genus sp` classes (#34). Temperature 4.4675.
- Hierarchical H-CAST: job 52121226 (72/51/21 heads, Species@1 77.37 on the 0139af8c split) (#38).

**Pipeline**
- Detector checkpoints with small anchors or a recorded input size load through `detection.load()`
  (`src/small_objects.py`). Neither is stored in the weights.
- Full-flight prediction caches are re-predicted when the detector, score floor or H-CAST changes (#38, #40).
- `scripts/pull_annotations.py` and the `pull-annotations` skill delete from Label Studio only the
  task snapshot that was saved and backed up. Replaces `delete_completed_tasks.py` (#39).
- `scripts/review_load_by_threshold.py` / `slurm/submit_review_load.sh`: reviewer workload by
  detection threshold, the survey half of re-deriving the gates after a detector change.
- Reusable SLURM scripts live in `slurm/` (#36). DeepForest follows upstream (#37).

**Dependencies**
- DeepForest is pinned to `weecology/DeepForest@27dbb23e` (branch `boem-dinov3-1473`: main + PR #1473,
  DINOv3 RetinaNet). Return to `branch = "main"` once #1473 merges.

**Known limits**
- The new detector is ~2.3x slower than R50. `predict.batch_size` was benchmarked on R50 and should be
  re-benchmarked before a full-survey run.
- It flags ~1.5x more July frames for review than the previous detector at the gate. About a third of the
  boxes between 0.60 and 0.70 were real animals in a 20-box spot check; the rest were glint, foam or structure.
- 9.8 vs 6.0 false boxes per 1,000 empty validation tiles relative to the DINOv3 baseline.
- The zero-shot holdout has unlabelled birds on some rooftop and pier frames, so zero-shot precision is understated.

## 1.0.0 - 2026-11-04

First tagged release.

**Default models** (see `boem_conf/`)
- Detector: `1968e962/epoch29` (single class `Object`, accepted score floor `predict.min_score=0.70`).
  Published to Hugging Face as `weecology/deepforest-marine-biodiversity` (PR #3).
- Classifier: flat `a3dc30a0`, `use_metadata=false`, plus the hierarchical H-CAST head.

**Pipeline**
- Active-learning / full-flight prediction -> Label Studio review -> annotation download, with every
  annotation CSV mirrored in git under `annotations_backup/`.
- Reports regenerate from the prediction cache and annotations without a GPU (`report_only=True`).
- Review output carries an explicit `human_reviewed` column and `final_label`; the old `score=2.0`
  sentinel is gone. A box rejected in Label Studio is `FalsePositive`.
- Flights with fewer than 25 detected frames are reviewed in full.

**Evaluation and training data**
- Zero-shot holdout is pinned to `JPG_20260202_141900` + `JPG_20260201_134000` and dropped by
  flight column in `scripts/prepare_USGS.py`. Earlier splits leaked these flights.
- Family-rank dolphin boxes are dropped from the flat classifier (kept in the hierarchical one);
  dolphin species review folded into classifier training via IoU overlay.
- Classifier class-balance cap is configurable.

**Known limits**
- Flat-classifier zero-shot scoring of the latest retrain (49329504) is not done.
- No trustworthy in-distribution box recall exists for the production detector; report zero-shot
  and validation recall separately.
- Upgraded-camera imagery (13400x9528) is untested beyond a single frame.
