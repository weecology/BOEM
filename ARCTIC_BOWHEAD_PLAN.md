# NOAA 2025 Bowhead (Alaskan Arctic): Plan

Status: **Phase 1 done; Phase 2 test set uploaded to LS 226 (1,500 frames, 2026-12-13); session boem-3e. AMENDED 2026-12-13 (Ben, boem-00): Phase 4 round 0 uploaded alongside the test set: 50 frames each for arms A (top confidence), B (random), C (random detected) in LS 227; see 'Phase 4 rounds'.** Phase 1 zero-shot DONE: all 31 flights cached, summary in step 3; webapp env-config branch pushed (not merged/deployed). Arm D (LLM labels) round 0: 47 animals / 1,734 ice FPs labeled, fine-tune 55476027 done: ice FP/tile 0.167 -> 0.013, Gulf recall 0.708 -> 0.739. The root cancels were HiPerGator's idle-GPU watchdog (0% GPU for 1 h): see 'Idle-GPU kills' below. Fixed on this branch; 9 flights rerun as 55482118-27 (fl101 C/L/R, fl104 C/L/R, 208_106, 209_106, 211_108). No deletions.
Branch `arctic-bowhead`, worktree `/blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/arctic-bowhead`.

## Decisions (Ben, 2026-12-12)
- **Annotation budget: ~10,000 images over the whole campaign**, with plenty of Label Studio annotators. Three live arms are affordable (see Phase 4).
- **Taxa: all detected objects**, not only bowheads.
- **Cameras: all images**, including the oblique KAMERA left/right views. The point is transfer to new camera systems.
- **More imagery is still arriving from NOAA** (fl105–113 etc.). Start with what is on disk. New flights just become new manifest rows and symlink dirs.
- **NOAA keeps the originals**, so deleting our copy is recoverable from NOAA.
- **Do not use NOAA's labels or the VIAME predictions yet.** This tests our own generalization and how fast we reach a usable model. They are also excluded from test-set sampling, so they cannot bias it.
- **Webapp: same host** as the Gulf webapp.
- IR (`*_ir.tif`): not yet decided. Assumed out of scope for modelling for now.

## Decisions (Ben, 2026-12-12, after the server restart)
- **Full species from the start, no coarse classes**, so performance can be tracked per species over rounds. LS uses `arctic_taxonomy.json` (Gulf tree + 27 Arctic taxa, built by `scripts/arctic_taxonomy.py`; served from the `arctic-bowhead` branch on GitHub, so repoint `taxonomy_url` to `main` once merged). Ice and other non-animals = the existing `FalsePositive` box label.
- **Same LS server image folder as the Gulf** (`.../label_studio_data/BOEM`). Projects and on-disk CSVs stay separate. Arctic basenames (`bowheads_2025_*`, `<flight>_KBB_*`) cannot collide with Gulf ones. (Task image URLs are hard-coded to `BOEM/input/` anyway.)
- **Nikon position gap: not pursued.** This workstream is about AL and model performance, not geography. Frames without positions are simply not georeferenced (they are NOT deleted).
- **Pre-annotation: Test = none; Training / Validation / Review = model boxes pre-filled** (Ben, 2026-12-12). The pipeline's `_upload_for_annotation` already pre-fills; any Phase 4 arm uploaded by a script (random-all, random-detected) must pass the cached predictions as `preannotations` too, so all training arms get the same help and annotator time stays comparable.
- Zero-shot jobs lowered to 40 GB (peak RSS 19-24 GB); the group's 10-GPU cap is now the limit.

## Phase 0 findings
- The pipeline's `_collect_images` globs `*.tif` as well as `*.jpg`. Pointed at a KAMERA view folder, it would also run the detector on the IR frames. Fix without code changes: `scripts/arctic_manifest.py` makes per-flight **symlink dirs** of the RGB frames only, under `/blue/ewhite/b.weinstein/BOEM/arctic/imagery/<flight>/`. This also removes the repeated-folder-name collision.
- Flight naming: `<YYYYMMDD>_KAMERA_<fl>_<C|L|R>` and `<YYYYMMDD>_NIKON_<survey#>_<card folder>`, so `report._flight_date_str` parses the date. Nikon links are prefixed with the flight name because the `KBB_####` counter repeats across cards, and annotation CSVs key on basename.
- Report georeferencing reads `<flight>_captures.csv` (Basename/Lat/Lon/FlightLine) and `<flight>_cameras.csv` (Width/Height). The manifest script writes both to `/blue/ewhite/b.weinstein/BOEM/arctic/metadata/`; point `report.metadata_dir` there. Without a cameras CSV the report silently assumes 6464×4852.
- Positions: KAMERA comes from per-frame `meta.json` INS. Nikon comes from NOAA's `TEAM_B/exif_data/*_exif_latlong.csv` (19 of the card folders), and the remaining cards have timestamps only (`*_exif.csv`).
- Hard-coded paths in `src/`: only `land_filter.py` (not called by the pipeline), `usgs_annotations.py` (USGS prep only), `cluster.py` (dask tmp) and `sagemaker_gt.py` (env-overridable). Every annotation, crop, checkpoint and metadata path comes from config, so `arctic_config.yaml` can isolate everything.
- The classifier has `use_metadata: false`, so the Arctic latitude does not feed the classifier.
- **Manifest built 2026-12-12**: `/blue/ewhite/b.weinstein/BOEM/arctic/manifest.csv`, **134,209 RGB frames** (KAMERA 83,500 / 1.97 TB; Nikon 50,709 / 1.23 TB) in 33 flight dirs. Frame sizes are confirmed constant per camera (12768×9564 and 8256×5504).
- KAMERA flights cross midnight UTC (fl101: 0731→0801; fl104: 0808→0809). Each flight is named by its first date so it stays one unit.
- 38 macOS `._*` AppleDouble files in TEAM_B (4 KB, not images) are skipped.
- **18,785 frames lack a position**: 15,389 Nikon frames on cards with no NOAA `_exif_latlong.csv` (203 ×2 cards, 205, 206/102, most of 211, part of 206/103), plus fl104 right view (~3,336; probably missing `meta.json`). Not blocking for detection. TEAM_B also holds `*_ypr-position-log.csv` files that can likely fill the Nikon gap by timestamp.
- Benchmark script `slurm/submit_arctic_benchmark.sh`; full pass `slurm/submit_arctic_zeroshot.sh`.

## Phase 1 benchmark results (jobs 55422428 KAMERA fl103 C / 55422429 Nikon 208/104, 100 random frames each)
| | KAMERA | Nikon |
|---|---|---|
| End-to-end rate (incl. model load) | 0.20 img/s | 0.25 img/s |
| Peak GPU memory | 42.0 GB (B200 only) | 18.7 GB |
| Frames with a box ≥0.30 | 58/100 | 69/100 |
| Boxes 0.30–0.50 / 0.50–0.65 / ≥0.65 | 220 / 78 / 66 | 409 / 145 / 95 |
| Median box size | 42 px | 31 px |

Full pass upper bound: ~175 GPU-h (~118 KAMERA + ~57 Nikon).

**Finding: sea ice is the dominant zero-shot false positive.** Contact sheets of every box ≥0.65:
`/blue/ewhite/b.weinstein/BOEM/arctic/benchmark/review/{nikon,kamera}_ge065.jpg`. These are eyeballed, not annotated.
- About 70 of 95 (Nikon) and most of 66 (KAMERA) are ice floes, scoring up to 0.96 and labelled Megaptera / Mola / Morus / Ardea.
- Plausibly real: small white or pink blobs on water (birds); dark elongated shapes hauled out on ice or in leads (seals/walrus); faint sub-surface shapes (beluga/whale, or sediment); 2 brown objects on tundra.
- No unambiguous whale in either sample.

Consequences:
1. The Gulf score gate does not separate ice from animals, so the **zero-shot model cannot screen empty frames for deletion**: it would keep nearly every icy frame. Deletion waits for a fine-tuned model (already the plan).
2. **The first fine-tune round must include ice hard negatives.** Random-all (arm B) and random-detected (arm C) both supply them. AL round 0 should too: its detection-uncertainty selection will mostly surface ice.
3. Zero-shot classification at species level is meaningless here (Gulf names on ice). Score only Aves / Mammalia / Pinnipedia / Cetacea vs. "not an animal".
4. Annotators need an explicit **"ice / not an animal"** verdict in the LS label config (the existing FalsePositive label may serve).

## Early zero-shot look (2026-12-12, 4 Nikon flights + KAMERA benchmark, eyeballed, not annotated)
- 19,347 boxes >= 0.30; 2,444 >= 0.65 (Nikon 2,378 of 18,983; KAMERA benchmark 66 of 364). Median box 22 px.
- **Top 48 boxes (0.94-0.99) are all ice floes.** Highest: 0.988, Nikon 202/100, labelled Mola mola.
- **Real belugas are detected at 0.66-0.81**: a pod of 3 in 20250802_NIKON_203_101NCZ_8_KBB_6136.JPG and one in 20250802_NIKON_203_100NCZ_8_KBB_1749.JPG, labelled Bonaparte's gull / eider / pelican. Birds on a mudflat at 0.83 (202/100 KBB_4124). So the detector finds Arctic animals but ranks ice above them: score cannot separate them zero-shot.
- Dashboard: https://claude.ai/artifact/LPJLgGQtZG8yj4C7UBVaEp (snapshot from scripts/arctic_zeroshot_snapshot.py; re-run and re-upload to refresh).

## Goals
1. Run the production detector + classifier over all of this imagery (zero-shot).
2. Show the results in a **separate** webapp with its own login. Keep them out of Gulf totals and out of the BOEM webapp.
3. Use **separate** Label Studio projects (train / validation / review / test) and separate on-disk annotation storage.
4. Measure how the Gulf models generalize to a new region: detection and classification, zero-shot.
5. Measure fine-tuning efficiency: model quality as a function of the number of annotations (and annotator time) and of iterations.
6. Compare active learning (AL) against (a) random over all images and (b) random within detected images.
7. Later: delete frames from **this subset only** that have no predicted objects.

## What is on disk (surveyed 2026-12-12)
`/blue/ewhite/b.weinstein/BOEM/NOAA/2025_bowhead`, 3.0 TB.

| | TEAM_A_KAMERA (1.9 TB) | TEAM_B (1.2 TB) |
|---|---|---|
| Camera | NOAA KAMERA on Twin Otter N56RF: left / center / right views at a 21° angle | Nikon Z 8 |
| RGB frames | 83,500 `*_rgb.jpg` (fl101 14.0k, fl102 15.0k, fl103 28.9k, fl104 25.6k; fl104 right view is partial) | 50,742 `*.JPG`, 10 flights 08012025_202 … 08222025_211 |
| Frame size | **12768 × 9564 (122 MP)**, ~4× a Gulf frame. At patch 1000 that is ~130 patches per frame vs 35 in the Gulf | 8256 × 5504 (45 MP) |
| Other files | a co-registered `*_ir.tif` and `*_meta.json` (INS: lat/lon/alt/heading) for each frame | — |
| Position | per-frame `meta.json`; flying at ~390–410 m on transect | EXIF GPS IFD is **empty**; positions must come from `exif_data/Survey_Tracks` / ForeFlight KML matched on timestamp |
| Existing labels | `fl107/annotated_test` (1 image) | `08012025_202/model_test/viame_predictions.csv`: NOAA's VIAME detections, `bowhead` class, boxes ~200–280 px |

- fl105–fl113 hold only logs, INS and processed_results (~200–300 MB each) and no imagery. Either they were not delivered or were not flown.
- Leaf directory names repeat across flights (`center_view`, `100NCZ_8`), so `flight_name` must always be set explicitly (see the `flight_name` note in `boem_config.yaml`).
- Throwaway files: `fl101 - Copy (6)` (empty), `Thumbs.db`, `~$…xlsx`.

## Main risks to measure, not assume
- **Object scale.** The production detector (v1.1.0, e2bc547c) uses *small-object anchors*. Bowheads are large, and the November architecture work found 0% zero-shot recall on large rare classes (dolphins/rays). Whales may be missed, or split across 1000-px patches. Measure whale pixel size per camera first. Then decide among patch size, downsampling, or overlap so that whole whales fit in a patch.
- **Oblique geometry (KAMERA L/R).** GSD varies across each frame, and nothing like this is in the Gulf training data.
- **Closed-set classifier.** Arctic taxa (bowhead, beluga, bearded/ringed seal, walrus, polar bear, eiders …) are mostly not in the Gulf label set. Zero-shot classification can only be scored at higher ranks (Mammalia / Cetacea / Aves / Phocidae) through the taxonomic rollup. Species accuracy needs fine-tuning with new classes.
- **Score calibration does not transfer** (lesson of 2026-08-20). The 0.65 gate was set on Gulf imagery, so cache predictions at a lower floor and re-derive the gate on Arctic ground truth.
- **Rarity.** Whales appear in a tiny fraction of frames. A purely random test set will hold almost no positives.

## Separation design (all config-level; no changes to Gulf defaults)
| Layer | Gulf (unchanged) | Arctic |
|---|---|---|
| Hydra config | `boem_config.yaml` | new primary config `boem_conf/arctic_config.yaml` (`--config-name arctic_config`) that overrides **every** path below |
| Data root | `/blue/ewhite/b.weinstein/BOEM/...` | `/blue/ewhite/b.weinstein/BOEM/arctic/{annotations/{train,validation,review,test},prediction_cache,crops,reports,checkpoints,experiments}` |
| Annotation backup | `annotations_backup/` | `annotations_backup_arctic/` (same script with a `--src/--dst` arg) |
| Label Studio | "Bureau of Ocean Energy Management - …" | "NOAA Bowhead 2025 - Training / Validation / Review / Test" (+ one project per experiment arm, below), with its own `folder_name` storage dir |
| Comet | project `boem` | project `boem-arctic` (the webapp lists `{workspace}/boem` only, so nothing leaks) |
| Webapp | `/pgsql/boem-webapp/BOEM-webapp` | second checkout + conda env + cron, e.g. `/pgsql/boem-webapp/arctic`, with its own `.env`, port and login |
| Ledger | `JOB_LEDGER.md` | same file, `[arctic]` tag in each entry title |

Before the first run: grep `src/` for hard-coded `/blue/ewhite/b.weinstein/BOEM/` paths that bypass config, especially `gather_data` / training CSV discovery. If an Arctic annotation reaches Gulf training, or the reverse, the experiment is contaminated. Add one test that loads `arctic_config` and asserts every resolved path is under `BOEM/arctic/`.

Webapp changes (small PR to BOEM-webapp): read the Comet project name, the flight allowlist path and the site title from env vars (defaults = today's behaviour). Today `comet_utils.py` hard-codes `{workspace}/boem` and `gulf_flights.txt`.

## Phases

### Phase 0: Inventory (no GPU)
Build `/blue/ewhite/b.weinstein/BOEM/arctic/manifest.csv` with one row per RGB frame: path, team, flight, view, timestamp, lat, lon, altitude, width, height, IR path, bytes. KAMERA positions come from `meta.json`. Team B positions come from timestamp-matching against the track KML. Report frames per flight and frames without a position.

### Phase 1: Zero-shot inference over everything
- Production v1.1.0: detector e2bc547c/epoch14 loaded via `detection.load()` (small anchors are not in the weights) + flat classifier 0139af8c, on `origin/main`, **not** the shared checkout (which is still on c6ecec12@0.60).
- Write the cache at a **0.30 floor**, so later gate re-derivation and deletion screening need no rerun. The report uses the gate.
- First, benchmark 200 frames per camera for throughput and memory. Rough estimate: R50 does ~3.9 img/s on 31 MP; ViT-L is ~2.3× slower; scaling by pixel count gives **~65 GPU-hours total** (KAMERA ~50, Nikon ~13). As a SLURM array over flights × views, that is about one day of wall time.
- In the same pass, measure whale size in pixels from our own detections (not VIAME's).

### Phase 2: Fixed held-out test set (BEFORE any fine-tuning)
**Chosen 2026-12-12:** KAMERA **fl102** (C/L/R, 2025-08-01, ~15k frames) + Nikon **207** (103/104, 08-12) and **210** (106/107/108, 08-21): spread over the season. Written to `/blue/ewhite/b.weinstein/BOEM/arctic/test_flights.txt` when the sample is drawn. `scripts/arctic_test_sample.py`: per camera group (KAMERA center / KAMERA oblique / Nikon) 250 uniform + 250 detected (max score >= 0.30) = 1,500 frames, seed 20261212, written once to `arctic/annotations/test_sample.csv` and then fixed. Uploaded **without pre-annotations** (zero-shot boxes are mostly ice with Gulf names; pre-filling would anchor annotators on the model being scored). LS project 226. These flights must be excluded from every AL/random pool.
- Hold out **whole flights**, not frames (adjacent frames overlap), e.g. 1 KAMERA flight + 2 Team B flights, chosen for spread in date and area.
- Sample stratified: N uniform-random frames (measures false positives and empty-frame accuracy) + N frames with a detection ≥ 0.30. (VIAME/NOAA labels excluded per Ben.) Label each frame **exhaustively** (every animal, not only the detected ones), so recall is real.
- LS project "NOAA Bowhead 2025 - Test". Never used for training or selection.
- Report two numbers, labeled separately: Arctic **zero-shot** recall/precision (pooled TP/GT at the gate, IoU 0.3), and the existing Gulf validation numbers. Do not use DeepForest `validate()` box_recall (it is a per-tile mean). Split by camera (KAMERA-center / KAMERA-oblique / Nikon) and by taxon group. Classification: accuracy at species / genus / family / class rank via the rollup.

### Phase 3: Separate webapp
Deploy as above once the Phase 1 reports are logged to `boem-arctic`.

### Phase 4 rounds (AMENDED 2026-12-13, Ben; replaces the "fast loop" draft of the same day)
Arms keep the experiment's structure; what changed is size and timing.
- **50 frames per arm per round.** Open question this answers: does a model trained on ~1M Gulf boxes change at all from 50 Arctic frames,
  and which 50? No sweep over round size (no time); 50 it is.
- **Rounds start now, alongside the LS 226 test labelling,** not after it. LS 226 is the score only: use it sparingly and never to pick
  frames or tune a selection rule, so we do not overfit to it. A rigorous study would add a second, final hold-out; not needed for this
  preliminary work.
- Every arm starts from e2bc547c with the same recipe; all selections and labels are kept so any round can be re-scored later.
- Arms (round 0 scored with the zero-shot caches, so no GPU):
  - **A_top_confidence**: the 50 frames with the highest max detection score (ties: mean box score). Ben's choice. Round 0: max 0.988-0.996,
    13 flight dirs (24 from fl103 C/L), 546 pre-filled boxes. Expect almost all sea ice (the arm-D review found no animal among the top
    frames): a test of whether the most confident false positives alone are enough to retrain.
  - **C_random_detected**: random among frames with a box >= 0.30 (median max 0.70, 16 flight dirs).
  - **B_random**: random among all held-in frames (28/50 have a box >= 0.30; 19 flight dirs).
  - **D_llm**: unchanged (Claude labels, no human), round 0 done; see below.
- One LS project for the human arms: **LS 227 "NOAA Bowhead 2025 - Training"**, 150 tasks uploaded 2026-12-13. Arms are disjoint; the arm of
  each frame is in `arctic_experiments/round_0_selection.csv` (committed) and `/blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/round_0/selection.csv`.
  Pre-fill: boxes >= 0.65 (the pipeline's gate) as "Object", no species, same zero-shot boxes for every arm. Labels must be exhaustive.
- Per round, per arm: pull the arm's labels, fine-tune e2bc547c on the arm's cumulative labels + Gulf replay
  (`scripts/arctic_finetune_detector.py` recipe), score on the labelled part of LS 226 (n per camera group reported) and on Gulf val.
  Rounds > 0 select with each arm's own fine-tuned detector (not written yet: `scripts/arctic_arms.py` refuses round > 0).
- Not yet decided: Review project use.
- **Annotator time per image (Ben, 2026-12-14): record it for every arm and for LS 226.** Per image only, not per box.
  Commit e11c7bb (also branch `ls-lead-time` for main) makes `download_completed_tasks` write `task_id`, `lead_time`
  (seconds on the image) and `annotated_at` on every CSV row. Pull LS 226/227 only from code that has it: pulls delete tasks
  from the server, and the timing goes with them. Values repeat on each of an image's rows, so dedupe on `task_id` before summing.
  Report per arm and round: total annotator hours, median s/image, s/image split into empty vs non-empty frames, and the
  LS 226 recall gain per annotator hour (the fine-tuning-efficiency axis, alongside frames and boxes).
  Baseline from the 67 tasks already done (live export 2026-12-14, `/blue/ewhite/b.weinstein/BOEM/annotations/ls_timing/`):
  LS 226 from scratch, 59/60 frames empty, median 41 s per frame; LS 227 (7 frames, every pre-filled box rejected), median 33 s.

### Phase 4: Fine-tuning efficiency + AL vs random
Three arms, all starting from the same production checkpoints with the same recipe and the same per-round budget, all scored on the Phase 2 test set every round:
- **A. Active learning**: the pipeline's selection. Note: the `taxonomy` strategy keys on classifier predictions, which are meaningless for Arctic taxa at round 0. Round 0 therefore needs a detection-uncertainty strategy (score band / disagreement), switching to taxonomy once the classifier knows the new classes.
- **B. Random, all images** (mostly empty frames: cheap to label, teaches empty-frame rejection).
- **C. Random within detected images** (detection ≥ floor).

- **D. LLM-assisted annotation, no human** (added by Ben, 2026-12-12). Claude reviews every model box in the selected frames and labels it animal (species where it can tell) or FalsePositive; no human touches these labels. The fine-tuned detector is tracked as its own experiment (Comet `boem-arctic`, tag `arm-D-llm`), scored on the same human test set as A-C, so it measures how far automation gets without annotators.
  - Round 0 selection (`scripts/arctic_llm_arm_select.py`): 300 frames drawn at random from frames on finished non-test flights with a zero-shot box >= 0.65; every cached box >= 0.30 in them is reviewed (3,886 boxes). Not the literal top 300: those all score >= 0.88, sit on two surveys, are almost all ice, and exclude every beluga seen so far (0.66-0.81).
  - Limits, by design: labels cover model proposals only (an animal the model never boxed stays unlabelled and becomes background); species calls from 150 px crops are coarse; FalsePositive boxes become hard-negative tiles.
  - Training: production detector e2bc547c (small anchors) fine-tuned on the arm-D tiles, recipe in `scripts/arctic_finetune_detector.py`. Gulf validation tracked for forgetting.
  - Its labels are never mixed into the human arms or the test set; they live under `arctic/experiments/llm_arm/`.
  - **Round 0 status (2026-12-12): labels done, fine-tune job 55470296 failed on an import; rerun as 55476027.** Review in three passes: 150 px contact sheets of all 3,886 boxes (`pass1.csv`); 3x zoom of the 2,127 left uncertain (`scripts/arctic_llm_arm_pass2.py`); a context look at 70 animal candidates. Result (`arctic/experiments/llm_arm/round_0/labels.csv`): **47 Animal** (39 beluga, 7 seal on ice or in leads, 1 bird in flight), **1,734 FalsePositive** (ice floes, brash, melt holes, tundra), **2,105 Uncertain**. Uncertain boxes are mostly 7-20 px white fragments indistinguishable from small birds at this resolution; their tiles are dropped, never labeled background. 20 of the 47 animals came from flight 202/100 (belugas in open water); 13 from 204/101.
  - What the review found that the model did not: animals score as low as 0.30 (median 0.66); the crop classifier calls belugas *Morus bassanus* (gannet) most often; the cached scores of ice reach 0.99. Possible but unconfirmed: dark shapes in shallow water (2 boxes, ~280-570 px, flight 203/101) that could be a large whale or a sandbar; a brown object in open water (b02768) that could be a walrus or debris; dark dots in a lead (b03742-49) that could be swimming seals or birds. These stay Uncertain.
  - **Round 1 (Ben, 2026-12-13: go).** Re-run the arm-D checkpoint over the 23 held-in flights. Then LLM-review its new top detections: same design as
    round 0, 300 random held-in frames with an arm-D box >= 0.65, excluding round-0 frames and the test flights, with every arm-D box >= 0.30 in them reviewed.
    Then fine-tune again. Also produce the zero-shot vs arm-D comparison of detection count and box size that Ben asked for.
    - `scripts/arctic_detect.py` (+ `slurm/arctic_detect.sh`) runs detection only (no classifiers, so none of the GPU-idle stages), 1 frame per batch, one
      flight per predict call, resumable in 200-frame chunks. Smoke 55545892/55546344 showed it reproduces the zero-shot caches exactly (KAMERA 1,720/1,720,
      Nikon 720/720 boxes), so the caches are the zero-shot baseline. Pitfall found: one DeepForest predict call over mixed frame sizes shifts boxes by whole
      patches (Nikon in a KAMERA batch).
    - Smoke comparison (`scripts/arctic_compare_detections.py`; 200 frames unseen by arm D, 100 fl101_C + 100 208_104):

      | gate | model | boxes/frame | % frames with box | median size px (p25-p75) | % boxes >128 px |
      | --- | --- | --- | --- | --- | --- |
      | 0.65 | zero-shot | 2.00 | 59.0 | 72.7 (38.7-128.5) | 25.2 |
      | 0.65 | arm D | 0.22 | 16.5 | 42.8 (27.4-56.2) | 7.0 |
      | 0.30 | zero-shot | 12.20 | 81.5 | 50.7 (27.1-99.7) | 17.0 |
      | 0.30 | arm D | 1.42 | 43.5 | 35.9 (18.9-53.6) | 5.3 |

      Arm D removes ~90% of boxes, the large ones (ice floes) most. Fewer boxes is only good if the animals survive, which needs LS 226.
    - Full pass DONE 2026-12-13: 23 jobs 55546626-51 + resumes 55575812-17 (KAMERA ~1,700 frames/h outran the limits). All 106,826 held-in frames,
      no duplicate boxes. Out `arctic/experiments/llm_arm/round_1/predictions/<flight>.csv`.
    - **Full comparison** (`round_1/comparison.csv`; Nikon 202/203/204_101 include arm D's round-0 training frames):

      | gate | camera | frames | zero-shot boxes/frame | arm D boxes/frame | zero-shot % frames | arm D % frames | zero-shot median px (p25-p75) | arm D median px (p25-p75) | zero-shot % >128 px | arm D % >128 px |
      | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
      | 0.65 | KAMERA C | 24,419 | 1.07 | 0.34 | 28.8 | 15.3 | 70.4 (38.5-114.7) | 34.8 (20.1-59.2) | 21.3 | 5.4 |
      | 0.65 | KAMERA L+R | 44,112 | 1.33 | 0.37 | 32.9 | 17.3 | 67.4 (37.8-111.0) | 34.9 (21.4-59.0) | 20.3 | 4.9 |
      | 0.65 | Nikon | 38,295 | 0.47 | 0.03 | 21.2 | 2.5 | 57.8 (24.1-131.3) | 42.1 (26.2-72.7) | 25.8 | 8.1 |
      | 0.65 | All | 106,826 | 0.96 | 0.24 | 27.8 | 11.5 | 67.1 (35.9-114.9) | 35.2 (20.9-59.6) | 21.5 | 5.2 |
      | 0.30 | All | 106,826 | 5.82 | 1.21 | 50.8 | 29.6 | 43.3 (20.6-87.9) | 26.0 (15.0-44.7) | 14.1 | 3.6 |

      At 0.65 arm D keeps 25% of boxes (25,807 of 103,006): KAMERA 31%, Nikon 6%. Median box size halves (67 -> 35 px), and boxes >128 px fall
      from 21% to 5%. Arm D removes the big ice floes and keeps small objects, now mostly 16-64 px.
    - **Round-1 selection** (`scripts/arctic_llm_arm_select_r1.py`, seed 20261214): 300 frames (275 KAMERA, 25 Nikon), 2,085 arm-D boxes >=0.30, 21 sheets
      in `round_1/sheets/` (sheet k, tile i = row k*100+i of `round_1/boxes_to_review.csv`).
    - **Pass 1 done 2026-12-14** (`round_1/pass1.csv`, merged in `round_1/pass1_boxes.csv`): 549 Animal candidates, 591 Uncertain, 945 FalsePositive.
      Round 0 had 70 candidates, so arm D's proposals hold far more animals. One fl103_L frame (bowheads_2025_fl103_L_20250803_202301.542295_rgb.jpg) has
      a 263-bird flock on a mudflat (dark birds with white patches, probably eider/brant). Without it there are 286 candidates on 132 frames.
      Candidate types: seals hauled out on snow or ice (many, KAMERA fl101/fl103: dark elongated bodies with shadows); flocks of birds on water or mudflats;
      birds in flight (white, wings spread); pale elongated shapes in water (beluga candidates). The false positives are now whitecaps and wave glint on open
      water, muddy-wave texture, sun glint, rock, plus a few boats/debris (sheet 07 tiles 13 and 18, sheet 18 tile 45). No longer mostly ice floes.
    - **Passes 2-3 done 2026-12-14 (session boem-d4).** Pass 2 (`arctic_llm_arm_pass2.py round_1`, verdicts `round_1/pass2.csv`): of 591 Uncertain, 8 Animal,
      301 FalsePositive, 38 to context, 244 stay Uncertain. Pass 3 (`scripts/arctic_llm_arm_pass3.py`, codes `round_1/pass3.csv`): 331 context crops plus
      one overview of the flock frame (dark birds rafting on brown water off tundra: accepted as 264 birds). Merge `scripts/arctic_llm_arm_labels.py` ->
      `round_1/labels.csv`: **454 Animal** (325 Aves, 57 Phocidae, 53 beluga, 19 Mammalia = marine mammal of unclear species), **1,259 FalsePositive,
      372 Uncertain**. Pass 3 noted: geese on tundra (fl101_R), eider-like ducks on water (fl103/fl104), belugas in open water (fl103_L/R, fl104),
      many seals on ice (fl101); NIKON 211_108 overcast frames hold fusiform shapes, probably belugas, mostly left Uncertain. Tiny white flecks
      on fl103_R water (whitecaps or small birds) left Uncertain.
    - Tiles (`arctic_llm_arm_tiles.py round_1`): train 140 animal / 739 hard-negative / 430 water (498 boxes); val 29 / 166 / 99 (30 boxes).
      Training dir `round_1/cumulative/` = round 0 + round 1 CSVs (column `round`) with symlinked tiles: train 539 boxes, val 33 boxes.
    - **Decision (boem-d4): round k is trained from e2bc547c on all rounds' labels, same recipe**, so rounds differ only in data; not chained from
      the previous checkpoint. Step stays 300 frames per round (Ben 2026-12-14: keep the iteration step).
    - Jobs: 55691664 fine-tune (tag arm-D-llm-r1, data round_1/cumulative); 55691665 score-only (`--epochs 0 --init` round-0 ckpt on round_1 val:
      frames round 0 never saw; tests whether round 1 adds anything beyond round 0, still on LLM labels).
    - Distillation vs overfitting (Ben's question): LLM-label val scores can't separate them. The test is LS 226 (human): score e2bc547c,
      r0 afecd4ee and r1 on it; gains on LLM val without gains on LS 226 = fitting the reviewer.
    - **Results.** 55691665 (r0 ckpt on unseen r1 val, 30 boxes): recall 0.40, FP per negative tile 0.211 (vs 0.013 on its own val): round 0's FP
      suppression did not transfer to round-1 frames. 55691664 (r1, ckpt `round_1/cumulative/checkpoints/arm-D-llm-r1_7fcade73.ckpt`), e2bc547c -> epoch 8
      on cumulative val (33 boxes): recall 0.485 -> 0.455, precision 0.109 -> 0.441, FP/neg tile 0.232 -> 0.034, Gulf recall 0.708 -> 0.754 (no forgetting).
      Comet logged nothing (API key invalid); numbers are in ~/logs/arctic_ft_5569166[45].out and the .json history.
  - **Round 2 (Ben 2026-12-14: go).** Detection 55703715-39 (r1 ckpt, 23 held-in flights, `round_2/predictions/`, map `round_2/jobs.txt`). Next: select
    300 frames (generalize `arctic_llm_arm_select_r1.py` to exclude rounds 0-1), 3 review passes, labels, tiles, fine-tune r2 from e2bc547c on rounds 0-2.
    - **Done 2026-12-18 (session boem-49, after the outage).** Detection finished (55703731-39 released). `arctic_llm_arm_select_r1.py SHEET_DIR 2`
      (now takes the round; seed 20261218): 300 frames, 1,073 boxes (round 1 had 2,085), 11 sheets. Pass 1: 533 Animal, 484 Uncertain, 56 FP.
      Pass 2: 7 Animal, 129 Context, 288 FP, 60 Uncertain. Pass 3: 544 context tiles plus 2 flock frames. `flocks.csv` (new, read by
      `arctic_llm_arm_labels.py`) holds one verdict per flock: fl103_L 185648 = 73 geese on tundra (Aves); fl101_L 005218 = 52 "candidates" that
      a 500 px zoom showed to be angular brash ice (set Uncertain, so dropped rather than trained as background). Labels: **465 Animal
      (221 Aves, 117 Phocidae, 90 beluga, 37 Mammalia), 362 FalsePositive, 246 Uncertain.** New this round: beluga groups with calm "footprints"
      in sun glint (fl101_L), clearly identified belugas on Nikon 208/209, possible whales with spray on Nikon 208_104 (left Mammalia), gulls
      in flight at ~30 px (fl103_L). Whitecap flecks on green water remain Uncertain, as in round 1.
      Tiles: train 218 animal / 187 hard-neg / 241 water (368 boxes); val 90 / 98 / 92 (96 boxes). `round_2/cumulative` = rounds 0-2
      (train 907 boxes, val 129). Jobs 55958741 (r2 fine-tune from e2bc547c) and 55958742 (r1 ckpt score-only on the new val, because val
      grew 33 -> 129 boxes and r1's own numbers are not comparable).
  - Tiles (`scripts/arctic_llm_arm_tiles.py`, 1000 px, split 80/20 by frame): train 24 animal windows (41 boxes), 1,023 ice hard-negative, 554 water; val 3 animal windows (3 boxes), 192 hard-negative, 107 water. Three val animals means arm-D val recall is not a result; the readouts are ice false positives per val negative tile, Gulf val pooled recall/precision (forgetting), and later the human test set.
  - Fine-tune (`scripts/arctic_finetune_detector.py`, `slurm/arctic_finetune_detector.sh`): e2bc547c, 8 epochs, SGD lr 0.002 cosine, bf16, clip 1.0, positives x10 per epoch, plus 2,000 fresh Gulf train tiles per epoch; scored at epoch 0 and every epoch on Arctic val, Arctic val negatives and a fixed 2,000-tile Gulf val sample; pooled @0.65, IoU 0.3. Checkpoint and history JSON in `arctic/experiments/llm_arm/round_0/checkpoints/`.

Outputs: learning curves of detection AP / pooled recall at the gate, and classification accuracy per rank, plotted against (i) number of images, (ii) number of boxes, (iii) **annotator seconds** (LS `lead_time`). That last axis is the fair one, because an empty frame costs far less to label than a flock.

**Updated after the 10k-image budget: run all three arms live, then reuse their labels for replay.** Proposed budget:
| Use | Images |
|---|---|
| Test set (Phase 2, exhaustive, held-out flights) | ~1,500 |
| 3 live arms × 6 rounds × 300 images | 5,400 |
| Reserve: review queue, new flights, a 4th arm if one is needed | ~3,000 |

Then the union of all three arms' labels (~5.4k exhaustively labeled frames) becomes the pool for **offline replay with 3–5 seeds per arm**. That gives error bars on the live result at no extra labeling cost. All arms must label exhaustively (every animal in the frame, empty frames confirmed empty) so that a frame's labels are valid whichever arm picked it.

**Earlier framing (kept for the reasoning): live arms vs. replay.** Running three live arms with humans triples the labeling.
- *Live*: each arm gets its own LS projects and annotation dirs (`arctic/experiments/{al,random_all,random_detected}/round_k`). This is realistic, but there is one run per arm with no seeds and 3× the cost.
- *Replay (recommended)*: label one large shared **pool** once, e.g. ~2–3k frames from the non-test flights as a union of uniform-random + detected-random + an AL selection, all exhaustively labeled. Then simulate every arm offline by "revealing" labels from the pool, with 3–5 seeds per arm. This is cheaper, has error bars, and needs no further annotation per round. Caveat: AL can only choose among pooled frames, so the pool must be large compared with the round budget and include a real random component.
- *Hybrid*: replay for the comparison, plus one live AL arm to confirm the replay result holds with real annotators.

Training should also fix whether Gulf data is mixed in as replay (to avoid forgetting) or the model is fine-tuned on Arctic alone. Recommendation: Arctic + a fixed Gulf subsample, with Gulf validation also tracked each round so any forgetting shows.

### Phase 5: Deletion of empty frames (THIS subset only; irreversible, /blue has no snapshots)
Preconditions:
1. Phase 2 zero-shot recall *at the screening threshold* is measured and accepted. Screen at a floor well below the gate (0.30, or lower if recall demands).
2. All test-set, pool and experiment frames are exempt, including **empties**: arm B and the empty-frame metrics need them.
3. ~~Confirm whether NOAA retains originals.~~ Yes (Ben, 2026-12-12).
4. Decide what happens to the IR `.tif` and `meta.json` next to each deleted RGB frame.
5. Write a deletion manifest (path, max score, bytes) to `annotations_backup_arctic/` and commit it before deleting.

Any model update before deletion means re-screening with the newer model. A fine-tuned Arctic detector after a round or two of labels is a much better screener than the zero-shot one, so **delete after Phase 4's first rounds, not after Phase 1.**

## Open questions for Ben (answered 2026-12-12, see Decisions; kept for the record)
1. Annotation budget and who labels (hours/week)? This decides live vs. replay in Phase 4.
2. Target taxa: bowheads only, or all wildlife (seals, walrus, belugas, birds, bears)? This sets the classifier label set and the LS label config.
3. Include the oblique KAMERA left/right views, or start with center only (~29.4k frames)?
4. Are fl105–fl113 images coming? Does NOAA have its own annotations beyond the VIAME `model_test`?
5. Is the IR imagery in scope (thermal is useful for whales/seals), or deleted along with RGB?
6. Webapp: same host as the Gulf one? Who needs the login?

## Idle-GPU kills (2026-12-12)
HiPerGator cancels any GPU job at 0% utilization for 1 h (docs.rc.ufl.edu/scheduler/idle_gpu_policy; email from
gpu_watchdog@rc.ufl.edu; sacct shows "CANCELLED by 0"). Two zero-shot stages broke that rule:
- **H-CAST, before the cache write.** `InferenceCropDataset` re-decoded the full 45 MP frame for every crop. With the 0.30
  floor that is ~10 boxes/frame, so hours of JPEG decoding at 0% GPU (seen live in 55424056 with py-spy; 1 GB GPU
  memory, 0%). This killed fl101 C/L/R with no cache. Fix: `classify_dataframe` sorts rows by image and the dataset
  keeps the last decoded frame, so each frame is decoded once; output order is restored (checked against per-row crops).
- **Crop export + report, after the cache write.** These are CPU-only. They killed fl102 C/L/R and 207_104, but only after their
  caches were complete. Fix: new `cache_only` flag (boem_config, default false) returns right after
  `pool_predictions.csv`; `slurm/submit_arctic_zeroshot.sh` sets it. The report runs later as a CPU `report_only=True` job.
- The policy forbids fake GPU load and recommends a GPU job chained to a CPU job, which is the setup now used.
- **Third stage, not fixed yet: the flat crop model inside DeepForest `predict_tile`** (non-metadata path, `src/detection.py`). After detection, DeepForest runs the CropModel once per frame (a new `trainer.predict` each time). `BoundingBoxDataset` reads each crop with a rasterio window on the JPEG, so the frame is decoded again for every crop, in the main process. GPU sits at 0-2% with brief spikes, ~22 frames/min on KAMERA (py-spy on 55482120, 2026-12-13). The fl101 reruns are in this stage. If the watchdog keeps killing it, the fix is to call `predict_tile(crop_model=None)` and classify the flat crops with our own decode-once loader, the way `hierarchical.classify_dataframe` now does. Because DeepForest is pinned, patching it is not the route.
- Still exposed (resolved 2026-12-13): 55424028/31/32 (fl103 C/L/R) and 55424045/50/56 started on the old code. I left them running, because cancelling
  would lose 2-9 h of detection. If they are killed after the cache write, the cache survives. If they are killed in H-CAST, rerun them.

## Next step
1. **Test set uploaded 2026-12-13 (02:50 UTC):** LS 226 "NOAA Bowhead 2025 - Test" has 1,500 tasks, 1,500 unique frames, 0 predictions, 0 annotations (checked live). The sample is `/blue/ewhite/b.weinstein/BOEM/arctic/annotations/test_sample.csv` (seed 20261212), 250 uniform + 250 detected per camera group. By flight (detected/uniform): fl102_C 250/250, fl102_L 122/125, fl102_R 128/125, 207_103 7/9, 207_104 77/97, 210_106 134/93, 210_108 32/51; 210_107 (33 frames) drew none. The sample is now FIXED: do not redraw it. Next: annotators label LS 226 exhaustively. The upload needs `PYTHONPATH=.`.
2. **Phase 1 zero-shot DONE 2026-12-13:** all 31 flights cached (production v1.1.0, floor 0.30). The 32nd dir, `imagery/reports/`, is pipeline
   output, so earlier "of 32" counts were off by one. fl103_R (55506996) was the last, rc=0. Every KAMERA job got through the slow flat crop-model stage, so the
   decode-once flat-classifier fix stays on the shelf. Reports at the Arctic gate (`report_only=True`, CPU job) are not run yet.
3. **Zero-shot summary** (`scripts/arctic_zeroshot_summary.py`; per flight in `/blue/ewhite/b.weinstein/BOEM/arctic/zeroshot_summary.csv`):

   | camera | frames | boxes >=0.30 | frames >=0.30 | boxes >=0.65 | frames >=0.65 | % frames >=0.65 |
   | --- | --- | --- | --- | --- | --- | --- |
   | KAMERA C | 29,412 | 190,121 | 16,679 | 32,417 | 9,034 | 30.7 |
   | KAMERA L+R | 54,088 | 409,700 | 31,940 | 71,787 | 18,269 | 33.8 |
   | Nikon | 50,709 | 190,672 | 23,880 | 28,129 | 11,902 | 23.5 |
   | Total | 134,209 | 790,493 | 72,499 | 132,333 | 39,205 | 29.2 |

   At the Gulf gate, 29% of frames carry a box, nearly all of it sea ice (the arm-D review of 3,886 boxes found 47 animals). So the production 0.65 gate is
   unusable in the Arctic. The densest flights are fl101 (~3.3k frames >=0.65 per view) and the Nikon 208_104 / 210_106 / 211_108 transects. The quiet Nikon
   dirs (203, 204_102, 206_103, 205) have <5% of frames above 0.65, probably open water or land approaches; this is unchecked.
   The Arctic gate and the AL pool come from the LS 226 labels; arm D (ice FP/tile 0.167 -> 0.013) is the first candidate filter.
4. Webapp: BOEM-webapp branch `site-config-env` (clone `/blue/ewhite/b.weinstein/src/BOEM-webapp`) needs Ben's merge. Deploy = a second checkout on the webapp host (e.g. `/pgsql/boem-webapp/arctic`), own conda env, own `.streamlit/secrets.toml` login, own port, own cron running prepare_data.sh with BASE_DIR changed. Its `.env`: `COMET_PROJECT=boem-arctic`, `FLIGHT_ALLOWLIST=` (empty), `SCORE_GATE=0.65`, `SITE_TITLE/SITE_PAGE_TITLE=NOAA 2025 Arctic Bowhead Survey`, `SITE_SHORT_NAME=Arctic Bowhead Survey`, plus a tagline/about saying detections are zero-shot and mostly unreviewed. Tested locally on 2026-12-12: prepare.py OK, all pages render, landing 2,539 obs >= 0.65 on 6 flights.
5. **Phase 4 round 0 uploaded (boem-00, 2026-12-13):** LS 227 Training, 150 tasks (A/B/C x 50), 0 annotated. Next: annotators label LS 227 and LS 226; when an arm's 50 are done, pull, tile and fine-tune that arm (round-0 fine-tune per arm), score on the labelled part of LS 226.
7. Arm D round 1: review done (454 animals / 1,259 FP / 372 uncertain); r1 ckpt arm-D-llm-r1_7fcade73 done; round-2 detection 55703715-39 running (section D). Previously: when all 23 were complete, run `arctic_compare_detections.py` over all held-in flights, then select and review the round-1 frames (section D).
6. **Arm D round 0 done (55476027, 51 min).** Checkpoint `/blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_0/checkpoints/arm-D-llm_afecd4ee.ckpt` (Comet boem-arctic afecd4ee). Pooled @0.65, IoU 0.3, before -> after 8 epochs: ice FP per Arctic val-negative tile 0.167 -> 0.013 (50 -> 4 FP on 299 tiles; flat from epoch 2); Gulf val recall 0.708 -> 0.739, precision 0.987 -> 0.980 (no forgetting); Arctic val animals 0/3 -> 0/3 (n=3, not a result). LLM labels from 47 animals + 1,734 ice FPs remove nearly all ice false positives without hurting the Gulf. Whether they also lose real animals is unknown until LS 226 is labelled. Next: score arm-D-llm_afecd4ee and e2bc547c on LS 226 when it is labelled. Also consider a round 1, re-running the arm-D checkpoint over held-in flights and LLM-reviewing its new top detections.
## NOAA expert labels: not on disk yet (checked 2026-12-14)
Ben wants NOAA's expert annotations held out as the **final validation set**: separate from LS 226 and every arm, never trained on, and scored last with the same DeepForest-format pooled metrics.
They are not in the delivery. Everything label-like on /blue:
- `NOAA/2025_bowhead/TEAM_A_KAMERA/fl107/annotated_test/`: 1 frame with 56 green boxes burned into the pixels (about 15x21 px each, small white objects, no class, no coordinate file).
- `NOAA/2025_bowhead/TEAM_B/08012025_202/model_test/viame_predictions.csv`: 35 VIAME *model* detections (scored 0.77-0.98) on 6 frames, all "bowhead". These are model output, not expert labels, and 2 of the frames (`flt_305_*`) are from another survey.
- `NOAA/Camera B/annotations.viame.csv`: 70 expert polygons on 19 frames, all `bodo`, from a 2021 Sony survey. These are dolphins, not Arctic animals; they were already scored in July (`scripts/camera_b_evaluate.py`).
- The KAMERA flight logs and the file-summary xlsx hold no sightings.
Erin Moreland (email, 2026-12-08): Cynthia has about 300-400 bowhead and about 1,000 beluga annotations on an isolated GCP VM, in open water and sea ice. They were not part of the Globus copy. Erin said she queued "3 parent folders" but only TEAM_A_KAMERA and TEAM_B arrived.
Next: ask Erin or Cynthia for the annotation export (VIAME/DIVE CSV or JSON), the third folder, and which frames the labels cover. Then convert them to DeepForest CSV (`image_path,xmin,ymin,xmax,ymax,label`, basenames matching `arctic/imagery` links) under `arctic/annotations/noaa_expert/`, exclude those frames from every arm pool, and score last.

## Gulf-recall diagnosis (2026-12-14, session boem-d4)

Question (Ben): arm-D fine-tunes raise Gulf val recall @0.65 (e2bc547c 0.708 -> r0 0.739 -> r1 0.754, precision 0.987 -> 0.981). Can LLM-labelled
Arctic tiles really improve the Gulf? Checked: no leakage (sampled 2,000 Gulf val tiles share 0 tiles and 1 of 1,508 parent frames with
train_max_empty_0_10.csv). Hypotheses: (1) the 2,000 Gulf replay tiles per epoch (16k over 8 epochs) are just more Gulf training;
(2) a score shift across the 0.65 gate (Gulf FP 30 -> 45), not a better ranking; (3) seed noise (r0 vs r1 gap is ~15 of 3,105 boxes).

| arm | job | Arctic tiles | Gulf replay | seed | Gulf R@0.65 | Gulf AP |
|---|---|---|---|---|---|---|
| e2bc547c (production) | - | - | - | - | 0.708 | sweep |
| r0 afecd4ee | 55476027 | round 0 | 2,000/epoch | 20261212 | 0.739 | sweep |
| r1 7fcade73 | 55691664 | rounds 0+1 | 2,000/epoch | 20261212 | 0.754 | sweep |
| r1 seed 2 | 55718090 | rounds 0+1 | 2,000/epoch | 2 | | |
| Arctic only | 55718089 | rounds 0+1 | none | 20261212 | | |
| Gulf only | 55717840 | none | 2,000/epoch | 20261212 | | |
| Gulf only seed 2 | 55718091 | none | 2,000/epoch | 2 | | |

Gate sweeps (`scripts/arctic_gulf_gate_sweep.py`, gates 0.3-0.9 + AP; score-greedy matching, so @0.65 can differ slightly from the training
script's IoU-greedy numbers): 55717841 (e2bc547c, r0, r1) -> `arctic/experiments/llm_arm/gulf_gate_sweep.csv`; second sweep over the four
diagnosis checkpoints -> `gulf_gate_sweep_diag.csv`. Round-2 detection 55703731-39 was held so these start first, then released.
Reading: Gulf-only ~ r1 and Arctic-only <= e2bc547c => the gain is Gulf replay; recall up at the gate but flat AP => calibration shift.
