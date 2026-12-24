# BOEM Job Ledger

Append-only history of SLURM jobs submitted from this repo. Scoped to this
project only (the shared `~/logs/job_ledger.md` mixes in MillionTrees and
other repos, so it's not a reliable place to reconstruct BOEM-only history).

Format:

```
## <JOBID> — <YYYY-MM-DD HH:MM> — <script> — <STATE>
Why: <goal behind the run>
Result: <what happened — completed cleanly / failed with X / timed out at Y>
Next: <what to do next time / what unblocks this>
```

Log files live in `~/logs/<name><jobid>.out|.err` (check accounting with
`sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Start,End,Elapsed`).

---

## Backfilled: BRI (BRI_GOM_23_24_geotiff/2023-08-18) prediction pipeline

Status as of 2026-07-13: **blocked, not run since 2026-05-22.** Three
consecutive attempts to run the full active-learning/prediction pipeline
(`submit.sh` -> `main.py` -> `src/pipeline.py Pipeline.run()`) over the
64,805-image BRI pool each failed at a different stage. The last failure's
likely fix (retrained classification checkpoint) is now staged in
`boem_conf/classification_model/finetune.yaml` and `boem_conf/boem_config.yaml`
(both currently uncommitted on `check_augs`), but the fix has **not yet been
verified by rerunning against BRI**.

### 32303031 — 2026-05-13 16:15 — submit.sh — FAILED
Why: First attempt at inference-only active-learning pass over BRI
(no existing annotations for this flight yet).
Result: `IndexError: list index out of range` early in the pipeline.
Next: Debug and fix the indexing bug (see full traceback in
`~/logs/BOEM32303031.err`).

## 32722727 — 2026-05-19 14:58 — submit.sh (job-name BOEM_BRI) — FAILED (55s)
Why: Retry after the 05-13 IndexError fix; confirmed pool built (64,805
images after excluding existing) before failing.
Result: `ValueError: classification_model.use_metadata=True but no image
metadata matched flight 2023-08-18` (src/pipeline.py:98,
`_metadata_lookup_for_pool`) — BRI has no matching rows in
`report.metadata_dir` (`/blue/ewhite/b.weinstein/BOEM/metadata_aflight_csvs`).
Next: Either add BRI flight metadata, or disable metadata use for this
flight. -> led to adding `classification_model.use_metadata=False` override
in submit.sh.

## 33084407 — 2026-05-22 23:52 — submit.sh (+ use_metadata=False) — FAILED (~30s)
Why: Retry with `classification_model.use_metadata=False` added to work
around the missing-metadata error above.
Result: `RuntimeError: Error(s) in loading state_dict for CropModel` —
architecture mismatch loading
`.../UBFAI Images with Detection Data/classification/checkpoints/buffer_30/5a5d6698f2e74f1b8c21cdb0e187b080.ckpt`.
Checkpoint keys are `backbone.*` / `metadata_encoder.*` / `classifier.*`
(older CropModel class shape), but the installed deepforest's CropModel
expects `model.*` / `fc.*` — this is a stale checkpoint vs. currently
installed deepforest version, unrelated to the use_metadata flag.
Next: Retrain/point to a classification checkpoint saved with the current
CropModel class.

### Since 2026-05-22 (no BRI job submitted, but relevant changes landed)
- 2026-07-07/08, job 36539340 (`classification_BOEM`) — COMPLETED cleanly.
  Produced `training/classification/checkpoints/buffer_30/d8995ca8690046ce9dd775fb42f55cb1.ckpt`,
  now pointed to by `boem_conf/classification_model/finetune.yaml` (uncommitted
  change on `check_augs`). This checkpoint should match the current CropModel
  class and is the likely fix for 33084407's RuntimeError, but this has not
  been tested against BRI yet.
- 2026-07-07/08, job 36523583 (`BOEM_det_balanced`) — TIMEOUT at 24h wall,
  epoch 16/20. Per-epoch checkpoint `training/checkpoints/a09c69331af8496380cbf99e3859d656/epoch16-val_cls0.0163.ckpt`
  is usable and now pointed to by `boem_conf/boem_config.yaml` (uncommitted).

**Next step to actually resolve BRI status**: resubmit `submit.sh` against
`BRI_GOM_23_24_geotiff/2023-08-18` now that both checkpoint configs point at
current-architecture checkpoints, and watch for a 4th failure mode before
assuming it's fixed.

## 37110906 — 2026-07-14 12:04 — submit.sh — FAILED (6m11s)
Why: Resubmit of the BRI pipeline now that `finetune.yaml`'s classification
checkpoint (job 36539340) and `boem_config.yaml`'s detection checkpoint (job
36523583) point at current-architecture checkpoints — attempting to clear
the 33084407 CropModel state_dict mismatch.
Result: Never got that far. `IndexError: list index out of range` in
`src/label_studio.py:432 download_completed_tasks()` —
`labeled_task['annotations'][0]["result"]` assumes every task returned by the
Label Studio "review" queue has >=1 annotation; some task in the
Bureau-of-Ocean-Energy-Management-Review project has zero. Crashes during
`check_annotations()`, i.e. before the pipeline ever reaches prediction or
loads either checkpoint — so this is the SAME bug family as 32303031
(2026-05-13), just never actually fixed; it simply didn't reproduce on
05-19/05-22 because those runs hit different, earlier errors first.
Next: Add a guard in `download_completed_tasks` (src/label_studio.py:432) to
skip/log tasks with an empty `annotations` list instead of indexing [0]
blindly. Once fixed, resubmit and watch for whether it then reaches the
checkpoint-loading stage cleanly (the seals array job, 37136785/37136972,
already confirms both updated checkpoints co-load fine via smoke_ckpt_37019549,
so that part should be clear).

## 37147247, 37147051, 37147052, 37147053 — 2026-07-14 — submit_upload_full_flight.sh — SUBMITTED
Why: Finish full-flight prediction + human review for the 2026 Gulf of Mexico
set. Of the five Gulf flights (Feb 1-2 2026, 329,097 images), only
JPG_20260202_141900 had ever had a full-flight pass (job 29183554, 2026-04-08);
its 379 uploaded images are all reviewed and returned to
`annotations/train/JPG_20260202_141900/`. The other four had no full-flight
predictions at all — only a random 500-image active-learning sample in
`.prediction_cache/pool_predictions.csv`. Jobs (one per flight, all with
`--skip-annotated` so already-reviewed images are not re-uploaded):
  37147247 JPG_20260201_134000 (96,063 imgs, ~7h expected)
  37147051 JPG_20260201_093500 (79,379 imgs, ~6h)
  37147052 JPG_20260202_094800 (60,693 imgs, ~4.6h)
  37147053 JPG_20260202_122400 (22,749 imgs, ~1.7h)
Runtime estimates scaled from 29183554 (70,176 imgs in 5h17m on hpg-b200).
Two code fixes were required first, both uncommitted on `check_augs`:
  1. `src/pipeline.py upload_full_flight` silently fell back to the
     active-learning pool cache when `.full_flight_predictions.csv` was absent
     — which is the exact state all four flights were in. It would have
     uploaded ~128 images from a stale 500-image random sample and printed
     "Full flight upload complete", looking done at <1% coverage. Fallback
     removed; only the full-flight cache is accepted.
  2. `src/label_studio.py:432 download_completed_tasks` — added the guard that
     37110906's entry (above) prescribed, since `upload_full_flight` calls
     `check_annotations()` on startup and would have hit the same IndexError.
     Tasks with an empty `annotations` list are now skipped, and `images` is
     no longer appended before the guard (which would have desynced the lists).
Note: 37147050 was the original submission for JPG_20260201_134000; it was
cancelled 34s in because it started before fix (2) landed and may have imported
the old module. 37147247 is its resubmission.
Result: pending as of writing.
Next: On completion, confirm each flight wrote `.full_flight_predictions.csv`
and that a "BOEM - Full Flight - <flight>" project appeared in Label Studio
with a plausible task count (141900 yielded 342 detection images from 70k, a
~0.5% hit rate — anything near the old 500-sample numbers means the pool cache
leaked back in). Then the 2026 Gulf set is fully queued for human review; the
detector used is a09c6933/epoch16, vs a1c5649 for 141900 — per Ben, both are
fine and cross-flight detector consistency is not a concern here.

## 37325655 — 2026-07-16 14:10 — submit_verify_metadata.sh — COMPLETED (13m36s)
Why: neaq and BRI have no rows in `report.metadata_dir`, so both hit the same
`use_metadata=True but no image metadata matched flight` ValueError that killed
BRI job 32722727 and seals task 37254762_12. `submit_seals_array.sh` warns that
the classifier "was trained with metadata (metadata_dim=32) and needs it at
inference", which — if true — would mean neither dataset can be classified at
all. Tested that claim against the current checkpoint (d8995ca8) directly.
Result: **The warning is wrong for this checkpoint; use_metadata=False is safe.**
  - `CropModel.load_from_checkpoint` restores `use_metadata: True` from the ckpt's
    own hparams, so the BOEM yaml flag does NOT change the architecture. Loaded as
    backbone + metadata_encoder + `classifier: Linear(2080 -> 69)` (2048 image +
    32 metadata), `model is None`. No state_dict error.
  - `forward(x, metadata=None)` returns valid logits — deepforest model.py:522-526
    zero-fills the metadata half rather than raising.
  - So `classification_model.use_metadata=False` only skips the *lookup*
    (pipeline.py:84-85), which is exactly what the missing-metadata datasets need.
  - Job 33084407's `state_dict` RuntimeError — the origin of the warning — was the
    stale `5a5d6698` checkpoint, not the flag, as that entry already suspected.
  - Bonus: the no-metadata path is also FASTER. detection.py:324-355 forces
    `workers=0` and runs image-by-image when a metadata_lookup is present ("leaves
    the GPU idle"); metadata_lookup=None takes the batched path at line 356.
Caveat (RESOLVED by 37327824 — see below): real vs zeroed metadata gave
*byte-identical* predictions here (mean AND max prob delta 0.0000), which looked
like the metadata branch might be dead. That was an artifact of this test, not a
finding — see the correction below. Do not cite the 0.0000 number.
Next: use `classification_model.use_metadata=False` for neaq/BRI.

## 37327824 — 2026-07-16 14:35 — submit_probe_encoder.sh — COMPLETED (16m)
Why: 37325655 measured zero drift between real and zeroed metadata, which would
mean the SpatialTemporalEncoder contributes nothing and the seals runs pay the
slow per-image path for a dead feature. Probed the encoder directly.
Result: **The encoder is alive; 37325655's zero-drift number was a bad test.**
  - Encoder output for neaq coords (41.4, -70.9, doy 82): 9/32 dims nonzero,
    out sum 4.11. Gulf (28.5, -89.0, doy 230): 10/32, sum 3.60. Non-trivial.
  - Linear(6,32) weights are trained, not collapsed: mean |w| 0.198, max 0.442.
  - Why 37325655 saw 0.0000: it fed `torch.randn` noise images. The model
    saturates on noise, so the small metadata logit shift disappears under
    softmax at 4dp. Any future drift test must use real crops.
  - Metadata is nonetheless a *minor* contributor: classifier meta-half mean |w|
    0.0146 vs image-half 0.1305 (ratio 0.112), and only ~9/32 dims fire at neaq.
  - Aside: (lat=0, lon=0, doy=1) gives 0/32 nonzero — "null island" is
    numerically identical to the zero-fill path. Never impute missing coords as 0.
Implication: zero-filling neaq/BRI loses a real but modest signal. That is
acceptable because those datasets have no metadata at all — the alternative is
not running. It does NOT follow that seals should drop metadata: seals has real
metadata, it contributes, so keep use_metadata=True there.
Next: quantify the actual accuracy cost on real crops before trusting neaq
species-diversity numbers as comparable to metadata-having flights.

## Correction: BRI imagery is raw undemosaiced Bayer, not "corrupted"
Investigated 2026-07-16 while scoping a BRI run. The 64,805 tifs in
`BRI/BRI_GOM_23_24_geotiff/2023-08-18` (479 GB, one date, ~37 camera-session
prefixes of ~1,300-1,800 frames) are **structurally fine but were never
demosaiced** — the raw Bayer mosaic is still present in every band.
Evidence (3184x2160, 3-band uint8, EPSG:32619):
  - 2x2 quadrant means are a textbook RGGB signature: (0,0)=42.7 R, (0,1)=128.7 G,
    (1,0)=129.2 G, (1,1)=180.7 B — the two greens match to within 0.5.
  - Even rows mean 85.7 vs odd rows 155.0; band-1 row-mean profile alternates
    81.1/148.4/82.0/149.3/... with period 2. This ~70-level line alternation is
    the "large striations" reported by eye.
  - No directional banding (row/col jitter ratio 0.93-1.01 over 8 random frames)
    and zero dropped scan lines, so this is not sensor/transfer damage.
Implication: the detector has only ever seen mosaic texture on BRI, so **every
BRI result to date is suspect**, and running the pipeline on these tifs as-is
would produce garbage regardless of any Label Studio upload cap. This supersedes
the "resubmit submit.sh and watch for a 4th failure mode" advice above — the
blocker is the imagery, not the pipeline.
Next: demosaic (e.g. `cv2.cvtColor(..., COLOR_BayerRG2RGB)`, pattern to be
confirmed) into a derived image dir, eyeball a contact sheet, and only then run
the pipeline. Do not chase the pipeline failures until the imagery is fixed.

## 37329130 — 2026-07-16 14:26 — submit_neaq.sh --array=19 — FAILED, OUT_OF_MEMORY (17m26s)
Why: first end-to-end pilot of the pipeline on neaq (`neaq_20220819_whale`, 192
images) — the dataset had never been run at all, and three blockers had just been
patched (flight_name collision, metadata gate, non-recursive image collection).
Result: **host-RAM OOM. MaxRSS 83.7GB against `--mem=90GB`**; DataLoader worker
killed, `Detected 1 oom_kill event`. Not a code bug — a resource request inherited
from a differently-shaped dataset.
Chain: `use_metadata=False` -> no metadata_lookup -> detection.py:356 takes
predict_tile's *batched* path instead of the per-image one (detection.py:324-355,
which forces workers=0). deepforest documents `dataloader_strategy="batch"` as
loading whole images with CPU parallelism, so each of the 5 workers holds a full
frame + its patch views. neaq frames are 9504x6336 whale / 8688x5792 belly (~60MP
/ ~50MP) vs UBFAI's ~6464x4852 (~31MP) — roughly 2x — so the 90GB that fits the
seals array does not fit neaq. Seals never hit this: it *has* metadata, so it
takes the slow per-image path, on half-size images.
Next: 37330544 retries the same pilot at `--mem=350GB` (b200 nodes have 2TB,
FreeMem 1.9TB — headroom is cheap). Only memory changed; workers=5 and
batch_size=64 left alone so the retry isolates one variable. If it OOMs again at
350GB, the cost is accumulating across the 192-image list rather than per-worker,
and the fix is chunking `image_paths` in `predict_boxes`, not more RAM.

## 37329936 — 2026-07-16 14:41 — submit_neaq.sh --array=0-18,20-39%4 — CANCELLED (5 tasks)
Why: released the remaining 39 neaq tasks on user instruction while pilot 37329130
was still loading models and had produced no prediction output.
Result: cancelled ~3m in once the pilot OOM'd, since all 40 would have hit the same
wall. No task reached an upload, so Label Studio was untouched. The `%4` concurrency
cap is what held the blast radius to 5 tasks.
Next: do not release the array again until a pilot has completed an upload
end-to-end. "Still loading models after 12 minutes" is not evidence of health —
checkpoint load alone takes ~10-13m on this cluster (see 37325655, 37327824).

## 37330544 — 2026-07-16 14:52 — submit_neaq.sh --array=19 @ --mem=350GB — FAILED, CUDA OOM
Why: retry of the 37329130 host-RAM OOM with 350GB instead of 90GB, memory the only
variable changed.
Result: cleared the host-RAM wall, then died on the GPU:
`torch.OutOfMemoryError: Tried to allocate 170.90 GiB. GPU 0 has a total capacity of
178.35 GiB` — inside `predict_step` -> RetinaNet `backbone` -> the first `conv2d`.
**`predict.batch_size` silently means different things on the two predict_tile paths**
(deepforest main.py:610-684):
  - `dataloader_strategy="single"` (taken when a metadata_lookup exists — seals):
    one image at a time, batch_size counts **patches**. boem_config's comment
    "64 fits all patches of an image in one pass" is written for this path.
  - `dataloader_strategy="batch"` (taken when metadata_lookup is None — neaq/BRI,
    detection.py:356): the `MultiImage` dataset, where each item is a whole image and
    `create_overlapping_views` returns `[N*num_windows, C, size, size]`. batch_size
    counts **images**. 64 images x ~70 patches (9504x6336 @ patch_size=1000) = 4,480
    patches in one forward pass -> 170.90 GiB.
So `classification_model.use_metadata=False` — nominally a flag about *metadata* —
silently changes the meaning of batch_size by a factor of ~70. Both neaq OOMs
(37329130 host, 37330544 GPU) are downstream of that one path switch.
Next: retry the pilot with `predict.batch_size=4` (~280 patches ~= 11GB, vs the
~85GB already allocated when the fatal conv ran); now set in submit_neaq.sh.
Keep --mem=350GB: the host-RAM pressure from workers=5 holding full 60MP frames is
real and independent of the GPU issue.
Landmine for the belly tasks: `MultiImage` docstring says "Images are expected to be
the same size" and it sizes the dataset from `paths[0]` only. neaq is uniform *within*
a camera dir (whale 9504x6336, belly 8688x5792) but a mixed dir would silently
mis-window. Verify per-dir uniformity before releasing the array.

## 38309076 — 2026-07-29 14:30 — submit_prepare_annotations.sh — SUBMITTED
Why: Rebuild detection/UBFAI crops + train.csv/test.csv after pulling 375 new
Label Studio tasks (2,504 annotation rows: 1,921 train / 175 validation / 408
review) via the new `scripts/download_annotations.py`. Tasks were NOT deleted
from the LS server, so a rerun would re-download them.
Note: this is the first prepare run since fixing `src/annotators.py:136`, which
had been writing validation and review downloads into `annotations/train/`.
Validation and review annotations now land in their own dirs; prepare_USGS
stage 0 reads all three subdirs per flight, so the merge is unaffected.
Watch: neaq flights ("Belly camera edited", "Whale camera edited", 242 of the
review rows) resolve imagery by bare flight_name under IMAGERY_BASE /
SCREENED_IMAGES_BASE — expect "imagery dir not found" skips for those.
Result: COMPLETED, 44m09s, MaxRSS 21.5GB of 64GB. Refreshed 50 flights (1 already
up to date); 118 flights skipped for missing imagery, including all three neaq dirs
("Belly camera edited", "Whale Camera Edited", "Whale camera edited") exactly as
predicted — those 242 review annotations did NOT reach training. Saved
train (582,531 rows), test (132,634 rows), zero_shot (22,996 rows) to
/blue/ewhite/b.weinstein/BOEM/training/crops. Hard-negative conversion:
27,010 nuisance rows -> 16,972 markers (train), 1,109 -> 797 (test). Post-relabel
dedup dropped 130,321 train / 5,848 test duplicate rows. Clean stderr.
Next: FIXED 2026-07-29 (uncommitted, scripts/prepare_USGS.py). Stage 0 assumed one
root_dir per flight, which neaq cannot satisfy: the LS flight_name is the *camera dir*
("Belly camera edited"), and that dir repeats under every date in
/blue/ewhite/b.weinstein/BOEM/neaq/<YYYY.MM.DD>/, so one flight_name spans 20 roots.
Added NEAQ_BASE + _neaq_image_index() (basename -> abs path, basenames carry the
capture date so they are globally unique: 74,404 files, 0 collisions), and rekeyed the
loop onto (containing dir, basename) so a flight can span many roots. Dry run: all
2,356 rows / 311 images across the 3 neaq flights resolve, 0 unresolved. Verified
end-to-end on "Whale Camera Edited" (24 patches, label Eubalaena glacialis) and
regression-checked on 2023_June20b_JPG (screened_images path unchanged).
The 114 other skipped flights are genuinely missing imagery — unrelated to neaq.
Rerun prepare_USGS to pick these up, but NOT while 38309080 is training (it would
rewrite the train.csv/test.csv underneath it).

## 38309080 — 2026-07-29 14:30 — submit_USGS_detection_augs.sh — SUBMITTED (afterok:38309076)
Why: New detection model on the refreshed annotation set. Defaults kept
(POSITIVE_BATCH_FRACTION=0.90, batch 64, lr 0.001, 10 epochs).
Result: RUNNING and healthy as of 2026-07-29 21:20 (5h50m elapsed). Comet
d1248ed881a847128752f86d1370add3. 4 epoch checkpoints written to
/blue/ewhite/b.weinstein/BOEM/training/checkpoints/d1248ed881a847128752f86d1370add3/
at ~72 min/epoch: val_cls 0.0207 -> 0.0170 -> 0.0164 -> 0.0163 (epoch00-03).
10 epochs projects to ~12h total, finishing ~03:30, well inside the 24h wall.
Note: stdout has not been written since 16:50 — the rich progress bar does not
flush to file, so log mtime is NOT a liveness signal here. Use the checkpoint dir
mtimes instead. Non-fatal: ~13 "Failed to plot ... Input must be valid geometry
objects" during "Logging training/validation dataset samples", so some Comet
sample visualizations are missing. sstat MaxRSS 244GB against --mem=200GB —
worth watching, though the job is alive and progressing.
Next: epoch03 already matches 36523583's best (epoch16 val_cls 0.0163) at
epoch 3 of this run — compare final metrics before swapping the checkpoint into
boem_conf/boem_config.yaml.

## 38309081 — 2026-07-29 14:30 — submit_USGS_classification.sh — SUBMITTED (afterok:38309076)
Why: New classification model on the refreshed crops, with
`classification_model.use_metadata=False` (added to the submit script) per user
request — no metadata this round.
Result: COMPLETED, 3h03m, all 45 epochs (Epoch 44/44). Checkpoint
/blue/ewhite/b.weinstein/BOEM/training/classification/checkpoints/buffer_30/dce4406478df4191b18e21362156eaf8.ckpt.
Comet logged use_metadata: False, confirming the override took. 69 classes kept /
6 dropped, 190,149 crops pooled, split by parent image (31,112 train / 1,410 test),
class balance downsampled 170,878 -> 51,416. Final: Micro-Average Accuracy 0.745,
Macro-Average Precision 0.632, val_loss 4.45. Weak classes at 0.0 accuracy include
Megaptera novaeangliae, Mergus merganser, Ardea herodias, Puffinus puffinus,
Sternula antillarum; Tursiops truncatus only 0.125.
**Architecture change — the "Next" note above was wrong.** Training with
use_metadata=False built a plain CropModel: this checkpoint's state_dict has only
`model.*` (model.fc.weight 69x2048), no metadata_encoder. The previous checkpoint
d8995ca8 has `backbone.*` / `metadata_encoder.*` / `classifier.*`. The two are NOT
interchangeable.
Next: pointing boem_conf/classification_model/finetune.yaml at dce44064 while it
still says `use_metadata: true` risks the same class of state_dict failure as
33084407. Set use_metadata: false there in the same commit as the checkpoint swap.

## (no job) — 2026-07-29 23:41 — config swap: metadata-free classifier goes live
Why: user asked for a classification model that does not depend on metadata. 38309081
had already produced one, so no new training run was needed — this is the wiring step
the previous entry's "Next" note called for.
Change (uncommitted, boem_conf/classification_model/finetune.yaml):
  checkpoint: d8995ca8690046ce9dd775fb42f55cb1 -> dce4406478df4191b18e21362156eaf8
  use_metadata: true -> false        (both in the same edit, per the 38309081 note)
Verified before swapping: `CropModel.load_from_checkpoint(dce44064)` succeeds; state_dict
top-level prefixes are `model.*` only with no metadata_encoder; model.fc.weight is
69x2048; the checkpoint's own config carries use_metadata False; label_dict has all 69
species. Note hyper_parameters['config'] and ['config_args'] are both None in this ckpt,
but load_from_checkpoint fills the config anyway — not a problem.
Verified after swapping: hydra compose of boem_config resolves
classification_model.checkpoint to the dce44064 path (file exists) and use_metadata to
python bool False, so Pipeline._use_classification_metadata() returns False and
_metadata_lookup_for_pool() short-circuits to None without needing report.metadata_dir.
Note: 38309081 trained on crops that EXCLUDE the 3 neaq flights, since prepare_USGS.py's
neaq fix is still uncommitted and unrun. Rerunning prepare_USGS (safe once detection
38309080 finishes) then retraining metadata-free would fold those in.
Next: commit the finetune.yaml swap; not yet committed. Weak classes carry over from
38309081 — Megaptera novaeangliae, Mergus merganser, Ardea herodias, Puffinus puffinus,
Sternula antillarum at 0.0 accuracy, Tursiops truncatus 0.125 — so any pipeline run on
this checkpoint will be unreliable for those.

## 38374816 — 2026-07-30 12:09 — submit_prepare_USGS.sh — SUBMITTED
Why: fold the 3 neaq flights into training. The neaq fix in scripts/prepare_USGS.py
(NEAQ_BASE + _neaq_image_index, rekeying the loop onto (containing dir, basename) so one
flight_name can span 20 date roots) is still uncommitted but present in the working tree,
and this is the first run that exercises it for real. Safe to run now: detection 38309080
COMPLETED 2026-07-30T04:05 (12h34m, MaxRSS 244GB), so nothing is reading
/blue/ewhite/b.weinstein/BOEM/training/crops/{train,test}.csv while they are rewritten.
Expect the 3 neaq camera dirs ("Belly camera edited", "Whale Camera Edited",
"Whale camera edited") to stop being skipped and contribute ~2,356 rows / 311 images.
The other 114 skipped flights are genuinely missing imagery and will still be skipped.
Result: **COMPLETED, 21m27s. The neaq fix works — all 3 flights landed.** Log lines
"using neaq fallback": Belly camera edited (72,942 images indexed across date dirs) ->
206 images refreshed; Whale camera edited (1,303 indexed) -> 101 images; Whale Camera
Edited (159 indexed) -> 4 images. Verified in
/blue/ewhite/b.weinstein/BOEM/training/crops/train.csv: 2,255 rows carry a neaq
flight_name (1,991 Whale camera edited / 258 Belly camera edited / 6 Whale Camera
Edited), plus 93 rows in test.csv. Their original_label distribution is Anatidae 795,
Delphinidae 369, Bird 291, Morus bassanus 232, Larus 155, ..., Eubalaena glacialis 41.
Totals: train 608,980 rows (was 582,531), test 134,154 (was 132,634), zero_shot 13,768.
Hard-negative conversion 26,224 -> 16,904 markers (train), 1,996 -> 862 (test); dedup
dropped 158,475 train / 6,219 test. The other 114 flights still skipped for missing
imagery, as expected.
Next: nothing for prepare. But note the detection model 38309080 finished BEFORE this
ran, so **the current detection checkpoint has never seen neaq** — a detection retrain
on these refreshed crops is the outstanding piece.

## 38309080 (result addendum) — detection trained on the PRE-neaq crops
COMPLETED 2026-07-30T04:05, 12h34m, all 10 epochs. Comet d1248ed881a847128752f86d1370add3.
Best val_classification 0.01436 (vs 0.0163 for the old a09c6933/epoch16), val_loss 0.0311,
epoch09 is the best checkpoint (epoch09-val_cls0.0144.ckpt). Zero-shot post-training:
box precision 0.863, box recall 0.033, empty-frame accuracy 0.998.
The low box_recall (0.056-0.062 val, 0.033 zero-shot) is NOT a regression — it is the
metric bug written up in deepforest_box_recall_issue.md: `RecallPrecision` increments
`num_images` on every frame but early-returns on empty frames before adding to the
numerator, so box_recall is ceilinged at num_nonempty/num_total. With a 90% empty-frame
diet the ceiling is ~0.10. Do not read it as detector quality; use
evaluate.evaluate_geometry, which strips empty rows.
Next: (1) boem_conf/boem_config.yaml still points at the OLD a09c6933/epoch16 checkpoint
— swap to d1248ed8/epoch09 or to a neaq-inclusive retrain; (2) retrain detection on the
38374816 crops so neaq is actually in the detector.

## 38374817 — 2026-07-30 12:09 — submit_USGS_classification.sh — SUBMITTED (afterok:38374816)
Why: retrain the metadata-free classifier on the neaq-inclusive crops. Supersedes
38309081/dce44064, which never saw neaq data. Submit script already carries
`classification_model.use_metadata=False`, so this stays a plain CropModel with no
metadata_encoder — same architecture as dce44064, more data.
Result: **COMPLETED, 3h04m, all 45 epochs.** Checkpoint
/blue/ewhite/b.weinstein/BOEM/training/classification/checkpoints/buffer_30/e79ca03e4e1b45f6820c009df6c190b5.ckpt.
Comet https://www.comet.com/bw4sz/boem/e79ca03e4e1b45f6820c009df6c190b5.
Pooled 72,596 per-image CSVs (was 72,285), 34,168 parent images -> 31,159 train /
1,391 test, **70 classes kept** (was 69) / 6 dropped, class balance downsampled
171,034 -> 48,997.
Headline vs 38309081/dce44064: Micro-Average Accuracy 0.745 -> **0.764**,
Macro-Average Precision 0.632 -> **0.638**, val_loss 4.45 -> **2.77**. Better on all three.
neaq's effect on the marine mammals is mixed:
  - Megaptera novaeangliae 0.00 -> 0.60, Tursiops truncatus 0.125 -> 0.54,
    Balaenoptera acutorostrata 0.20 -> 0.80, Halichoerus grypus 0.20 -> 0.67,
    Phoca vitulina 0.39 -> 0.78, Pelecanus occidentalis 0.41 -> 0.96,
    Sternula antillarum 0.00 -> 0.05, Calidris alba 0.00 -> 0.08.
  - **Eubalaena glacialis entered as the new 70th class at 0.0 accuracy.** It did not
    exist in the 69-class pre-neaq run, so this is not a regression — it is a new class
    the model has not learned. The pooled annotation set has 1,827 Eubalaena rows in
    train / 70 in test, and neaq contributed only 41 of the train rows, so the class was
    mostly already present in the data and only crossed the split-by-parent-image
    keep threshold once neaq was added.
  - Regressions to watch: Cepphus grylle 0.40 -> 0.83 (up), but Chlidonias niger
    0.95 -> 0.70, Anas rubripes 0.98 -> 0.90, Oceanodroma leucorhoa 0.33 -> 0.10,
    Gavia stellata 0.75 -> 0.94 (up). Still at 0.0: Ardea herodias, Mergus merganser,
    Puffinus puffinus, Phalaropus lobatus, Pluvialis squatarola, Podiceps auritus,
    Pterodroma hasitata, Eubalaena glacialis.
Next: boem_conf/classification_model/finetune.yaml still points at dce44064 (pre-neaq).
Repoint it at e79ca03e — same plain-CropModel architecture, use_metadata already false,
so the swap is a one-line checkpoint change. Then decide whether Eubalaena at 0.0 is
acceptable for the incoming data or whether right whale needs targeted crops.

## (no job) — 2026-07-31 11:40 — config swap: both pointers moved to current checkpoints
Why: both configs were stale — a pipeline run would have used neither of the models
trained on 07-29/07-30. User asked to update the pointers before the incoming data.
Changes (uncommitted):
  boem_conf/boem_config.yaml detection_model.checkpoint
    a09c69331af8496380cbf99e3859d656/epoch16-val_cls0.0163.ckpt  (job 36523583, TIMEOUT)
    -> d1248ed881a847128752f86d1370add3/epoch09-val_cls0.0144.ckpt  (job 38309080, 10/10 epochs)
  boem_conf/classification_model/finetune.yaml checkpoint
    dce4406478df4191b18e21362156eaf8.ckpt  (job 38309081, 69 classes, pre-neaq)
    -> e79ca03e4e1b45f6820c009df6c190b5.ckpt  (job 38374817, 70 classes, neaq-inclusive)
  use_metadata stays false; both old and new classification checkpoints are plain
  CropModels (model.* only), so this swap carries no state_dict risk.
Verified: both files exist on disk; hydra compose of boem_config resolves both paths to
existing files and use_metadata to python bool False. The classification checkpoint's
state_dict has top-level prefix `model` only (no metadata_encoder), model.fc.weight is
70x2048, and the ckpt's top-level `label_dict` has 70 entries including Eubalaena
glacialis. Note hyper_parameters {model, config, config_args} are all None — same as
dce44064, and load_from_checkpoint fills them in, so not a problem.
Next: commit. The whole working tree is still uncommitted on `augmentation-hard-negatives`
(neaq prepare fix, annotator dir fix, LS empty-annotation guard, both config swaps).

## 38458860 — 2026-07-31 11:40 — submit_USGS_detection_augs.sh — SUBMITTED
Why: the outstanding half of neaq inclusion. Detection 38309080 finished 07-30T04:05,
before the neaq-inclusive prepare 38374816 ran at 12:10 the same day, so the current
detector has never seen a neaq frame while the classifier now has. No code change
needed — the crops on disk are already right (train.csv/test.csv mtime 07-30 12:31,
608,980 / 134,154 rows, 2,255 neaq rows in train).
Defaults unchanged from 38309080 (POSITIVE_BATCH_FRACTION=0.90, batch 64, workers 32,
lr 0.001, 10 epochs) so this is a clean data-only comparison against
d1248ed881a847128752f86d1370add3.
One resource change: --mem 200GB -> 300GB. 38309080 reported sstat MaxRSS 244GB against
the 200GB request and survived, and this crop set is ~4.5% larger; a 12h job is not worth
losing to an OOM.
Result: PENDING (Priority) as of 11:40. Expect ~12.5h on hpg-b200 (~72 min/epoch).
Next: compare final val_classification against 38309080's 0.0144 — a data-only delta.
Do NOT compare box_recall between runs without accounting for empty-frame ratio; see
deepforest_box_recall_issue.md. If it beats 0.0144, repoint
boem_conf/boem_config.yaml detection_model.checkpoint at the new hash. Watch that MaxRSS
now fits under 300GB. Checkpoints land in
/blue/ewhite/b.weinstein/BOEM/training/checkpoints/<comet_hash>/ — use those mtimes as
the liveness signal, not the stdout log (the rich progress bar does not flush to file).

## 38458860 (result addendum) — detection augs, neaq-inclusive crops
COMPLETED 2026-08-01T01:59, 12h53m, all 10 epochs. Comet hash
6fd54c2201e14ce99de8634e4a7fe5cb. Best epoch08-val_cls0.0143, essentially tied with
38309080's d1248ed8/epoch09 0.0144 — folding neaq into the detector cost nothing and
gained nothing measurable on val_classification. Final-epoch val_classification 0.0252
is epoch09 noise, not the selected checkpoint.
Next: boem_conf/boem_config.yaml still points at d1248ed8/epoch09. Left alone
deliberately — the 2026-08-06 retrain (38834235) supersedes both, so the pointer swap
should happen once against that result rather than twice.

## 38834217 — 2026-08-06 14:05 — submit_prepare_annotations.sh (--mem=128GB) — SUBMITTED
Why: fold the 2026-08-06 Label Studio pull into detection/crops and the UBFAI training
CSVs. scripts/download_annotations.py wrote 62 new CSVs (train 3,012 rows / 130 images /
15 flights; validation 232 / 78 / 42; review 898 / 525 / 5). Most are re-downloads of
tasks left on the server by the 2026-07-29 pull — genuinely new imagery is 74 train, 1
validation, 283 review images. All 62 mirrored into annotations_backup/ and committed
(8b12eec); backup --check reports 0 new / 0 changed / 1,137 total.
Used submit_prepare_annotations.sh rather than submit_prepare_USGS.sh so the zero-shot
holdout is PINNED to JPG_20260202_141900 + JPG_20260201_134000. The 07-30 run
(38374816) used the unpinned script and drew JPG_20260202_094800 + JPG_2023_Dec14 at
random, so its train/test split is not comparable to anything before or after it.
Pinning from here on makes successive runs a data-only comparison.
--mem bumped 64GB -> 128GB on the command line (not in the file): 38309076 fit in 64GB
at 582k train rows, but the crop set has grown since and 38374816 asked for 128GB.
Stage 0 is incremental — only images whose annotation CSV is newer get re-cropped — so
expect roughly the 733 touched images to refresh, not the full tree.
Result: **COMPLETED, 28m35s.** Zero-shot holdout is the pinned pair
{JPG_20260201_134000, JPG_20260202_141900}, as intended. AWS source filter kept 419,012
human rows (dropped 4,095,159 machine); 398,887 rows / 63,644 images after the image
filter. Hard-negative conversion 26,589 -> 17,023 markers (train), 1,666 -> 811 (test);
post-relabel dedup dropped 165,593 train / 6,392 test rows.
Totals: **train 621,844 rows** (was 608,980), **test 132,578** (was 134,154),
**zero_shot 22,996** (was 13,768).
test shrinking and zero_shot nearly doubling is NOT data loss — it is the pinned holdout
swapping which flights sit in which split. 38374816 held out JPG_20260202_094800 +
JPG_2023_Dec14 at random; those flights are back in train/test now and the two pinned
flights left. Only train-vs-train comparisons against 38374816 are meaningful, and only
loosely; from 38834217 onward the split is stable and successive runs are clean
data-only deltas.
Next: none. 38834235 and 38834236 released from Dependency to Priority at 14:35.

## 38834235 — 2026-08-06 14:05 — submit_USGS_detection_augs.sh — SUBMITTED (afterok:38834217)
Why: retrain detection on the 08-06 crops. Defaults unchanged from 38458860
(POSITIVE_BATCH_FRACTION=0.90, batch 64, workers 32, lr 0.001, 10 epochs, 300GB), so
this is again a data-only delta.
Result: PENDING. Expect ~13h on hpg-b200.
Next: compare best val_classification against 0.0143 (38458860) and 0.0144 (38309080).
Do NOT compare box_recall across runs — see deepforest_box_recall_issue.md. If it wins,
repoint boem_conf/boem_config.yaml detection_model.checkpoint at the new hash; that
pointer is currently two retrains stale.

## 38834236 — 2026-08-06 14:05 — submit_USGS_classification.sh — SUBMITTED (afterok:38834217)
Why: retrain the metadata-free classifier on the same 08-06 crops. Runs concurrently
with 38834235; they read the crops read-only and use separate environments (.venv for
detection, .venv-classification for classification) so neither job's uv sync can mutate
the other's.
Result: PENDING. Expect ~3h.
Next: compare Micro-Average Accuracy against 38374817/e79ca03e's 0.764 and watch whether
Eubalaena glacialis moves off 0.0 accuracy — the 08-06 review pull added 283 new images
from the neaq camera dirs, which is where right whale crops come from. If it improves,
repoint boem_conf/classification_model/finetune.yaml at the new hash.

## 38834235 (result addendum) — detection, 08-06 crops, posfrac 0.90
COMPLETED 2026-08-07T03:40, 12h49m, all 10 epochs. Best val_classification 0.01369,
beating 38458860's 0.0143 and 38309080's 0.0144 — the 08-06 crop set is a real gain.
zero_shot_evaluation_val_classification 0.01305 against pretraining 0.1656.
Next: boem_conf/boem_config.yaml detection_model.checkpoint is now three retrains stale
(still d1248ed8/epoch09). Deliberately left alone again — the 39211658 posfrac-0.5 run
supersedes this, so the pointer swap should happen once against whichever of the two wins.

## 39211655 — 2026-08-11 15:33 — submit_prepare_annotations.sh (--mem=128GB) — SUBMITTED
Why: fold the 2026-08-11 Label Studio pull into detection crops before retraining.
scripts/download_annotations.py wrote 10 new CSVs (train 514 rows / 73 images / 8
flights; validation none; review 122 / 32 / 2). Unlike the 08-06 pull these are all
genuinely new labels, not re-downloads — the 08-06 session ran delete_completed_tasks.py
so nothing stale was left on the server. All 10 mirrored into annotations_backup/ and
committed (cea8855); backup reports 10 new / 0 changed / 1,271 total.
Used submit_prepare_annotations.sh so the zero-shot holdout stays PINNED to
JPG_20260202_141900 + JPG_20260201_134000, matching 38834217. That keeps this a clean
data-only delta against the 08-06 crops (train 621,844 rows / test 132,578 /
zero_shot 22,996).
--mem 128GB on the command line, as with 38834217. Stage 0 is incremental, so expect
roughly the ~105 touched images to re-crop, not the full tree. 38834217 took 28m35s.
Result: PENDING.
Next: none; 39211658 releases on afterok.

## 39211658 — 2026-08-11 15:33 — submit_USGS_detection_augs.sh — SUBMITTED (afterok:39211655)
Why: **POSITIVE_BATCH_FRACTION=0.5, down from the 0.90 default.** Every detection run to
date (38309080, 38458860, 38834235) reserved 90% of each batch for annotated images; the
resulting models are miscalibrated on empty frames, which is the bulk of real survey
imagery. 0.5 gives an even split of annotated images and hard negatives per batch.
Passed as `--export=ALL,POSITIVE_BATCH_FRACTION=0.5` rather than by editing the script,
so the file's 0.90 default is untouched and this run is reproducible from the ledger
alone. EXP_NAME auto-derives to detection_posfrac0.5_39211658.
Everything else is unchanged from 38834235 (batch 64, workers 32, lr 0.001, 10 epochs,
300GB, hpg-b200), so the only deltas against it are the 08-11 labels and the batch
fraction.
Result: PENDING. Expect ~13h.
Next: compare best val_classification against 38834235's 0.01369. Note this is NOT a
clean comparison — val_classification is a loss on the val set, and changing the batch
composition changes what the model is optimized for, so a slightly worse number here can
still be the better field model. Weight zero_shot_evaluation_val_classification and
per-image false positives on empty frames more heavily than val_classification.
Do NOT compare box_recall across runs — see deepforest_box_recall_issue.md.
Whichever run wins, repoint boem_conf/boem_config.yaml detection_model.checkpoint once;
it is currently three retrains stale at d1248ed8/epoch09.

## 39223916, 39225777 — 2026-08-11 — benchmark_inference.py — COMPLETED
Why: Size inference throughput on one B200 ahead of the incoming Globus survey, to
answer GPU utilization / sustainability / hours-per-TB at the configured batch size.
60-100 images from JPG_20260712_100400 (6464x4852, 5.6 MB, 35 patches at patch_size
1000). 39225777 runs each batch size in a FRESH process; 39223916 reused one process
and produced a false OOM at batch 32 from the prior case's fragmentation.
Result: THE CONFIGURED predict.batch_size=64 CANNOT RUN. deepforest's
predict_tile(dataloader_strategy="batch") batches IMAGES, not patches — MultiImage
__len__ is len(paths) and collate_fn flattens every crop — so batch_size=64 means
64*35=2240 patches in one forward pass, needing ~416 GB on a 179 GB card. 32/48/64 all
OOM. The comment in boem_conf/boem_config.yaml ("64 fits all patches of an image in one
pass") has the unit wrong; batch_size=1 already puts all 35 patches in one pass.
Throughput is INVERSELY related to batch size — bigger is strictly worse on both axes:
  batch  img/s  peak GB  h/TB      batch  img/s  peak GB  h/TB
      1   3.88      6.5  13.5         16   2.50    101.5  20.9  (from 39223916)
      2   3.69     12.8  14.2         24   1.49    152.2  35.0
      4   3.28     25.5  15.9         32+  OOM
      8   2.66     50.8  19.7
Peak memory is linear at ~6.4 GB per image in the batch. GPU SM utilization sampled
1-30% and bursty; memory at batch 1 is 6.5/179 GB = 3.6%. The workload is data-bound
(JPEG decode + Lustre read + patch construction), not GPU-bound — which is exactly why
raising the batch size hurts. One B200 at batch 1 = ~3.9 img/s = ~22 MB/s = ~13.5 h/TB.
Detection only; the CropModel pass was not measured.
NOTE: the batch_size=16 case in 39225777 died on `Disk quota exceeded` writing
hparams.yaml, not on OOM — /blue/ewhite is 33T/33T full. Its numbers above come from
39223916. Same quota failure killed 39211655 (prep_ann) and stranded 39211658.
Next: set predict.batch_size to 1 (or 2) and fix the misleading comment. Free /blue
before the Globus transfer lands. For a full survey, fan out across the 8 GPUs per
b200 node rather than raising the batch size.

## 39271997-39272011, 39272127-39272145 — 2026-08-12 11:31 — submit_all_flights.sh — RUNNING
Why: First pass over the 20 new JPG_202607* flights (533,893 images, ~3.3 TB) with the
detector repointed to a09c6933/epoch16 and the classifier to 56e8585a. Full coverage:
active_learning.pool_limit=null, so every image is scored rather than a 500-image sample.
Also the first run of the redefined human-review band (see below) at human_review.n=30.

Checkpoints: detection a09c69331af8496380cbf99e3859d656/epoch16-val_cls0.0163.ckpt;
classification buffer_30/56e8585add144d1eabba1f00c411b985.ckpt. The classifier was
verified to be model.* only with no metadata_encoder and 70 classes — same architecture
as the e79ca03e it replaces — so use_metadata stays false and nothing else moved.

Human review was redefined before this run. It used to be
  score >= 0.8 AND cropmodel_score < 0.3, then a second cut at cropmodel_score <= 0.6.
The second cut was implied by the first, so uncertain == filtered and
confident_predictions was ALWAYS EMPTY — every confident_predictions.csv logged to Comet
before today is an empty table, and "Images auto-annotated: 0" meant nothing. The 0.8
detection floor was also dead, since the pool is already cut at predict.min_score=0.85.
Worse, the rule excluded the genuinely ambiguous cases: it kept only cropmodel_score
< 0.3 and threw away the 0.3-0.6 band where the classifier is actually torn.
Now: score >= human_review.min_detection_score (0.85) AND
review_low (0.3) <= cropmodel_score <= review_high (0.6) -> review;
above review_high -> confident/auto-annotate; below review_low -> ignored as a likely
spurious detection. New keys live under human_review so that active_learning's
min_classification_score keeps its real meaning as a floor in select_images and report.

GOTCHA — check_annotations does not survive a parallel fan-out. All 20 jobs launched
with check_annotations=True, and each one downloads completed Label Studio tasks AND
DELETES them from the same shared project. The 7 that started together each pulled a
different count (914 / 894 / 894 / 893 / 710 / 245 / 241 / 236) because they were eating
each other's queue, and three logged HTTP 500 "Save with update_fields did not affect any
rows" deleting tasks a sibling had already removed. Not fatal — writes are per-task under
each task's own flight_name — but the pull got split at random across 7 jobs. The 10
still-pending jobs were cancelled and resubmitted as 39272127-39272145 with
check_annotations=False; the 10 already running kept the flag.
Next: pull annotations ONCE before a fan-out, then submit every flight with
check_annotations=False. Worth enforcing in submit_all_flights.sh rather than by hand.
Throughput lands in /blue/ewhite/b.weinstein/BOEM/throughput.csv (one line per flight:
images, bytes, wall seconds, img/s, hours-per-TB) to answer the per-TB-per-GPU question.

## 39272217 (L4/hpg-turin), 39272218 (B200/hpg-b200) — 2026-08-12 — submit_worker_sweep.sh — SUBMITTED
Why: Test whether the DataLoader is the bottleneck behind 39225777's result (throughput
inversely related to batch size, GPU utilization in the single digits). Sweeps
predict.workers 0/2/5/10 at batch_size=1 on the SAME 60 images of JPG_20260712_100400,
run on both an L4 (24 GB) and a B200 (179 GB). If the workload is data-bound, workers
should move throughput and the two GPUs should land close together; if the L4 is much
slower, the forward pass matters more than 39225777 suggested.
batch_size pinned to 1 because batch 4 peaked at 25.5 GB and does not fit an L4. A
trailing batch=2 case probes L4 headroom (12.8 GB on the B200, so it should just fit).
Each case runs in a fresh process. Fixed en route: the benchmark warmed up at a
hardcoded batch_size=32, which would have OOM'd the L4 before any case ran; it now warms
up at the smallest batch in the sweep.
NOTE: detection checkpoint changed under this work — config now points at
a09c6933/epoch16, while 39223916/39225777 measured d1248ed8/epoch09. Same RetinaNet and
same 256.8 MB file, and timing is dominated by decode+I/O, but this sweep is the first
measurement on the current checkpoint.
Result: COMPLETED (L4 9m58s, B200 3m59s). Workers is the lever ON THE B200 ONLY.
  B200 (batch=1): w0 1.47 img/s (35.6 h/TB) · w2 2.11 · w5 4.11 (12.7 h/TB) · w10 4.03
  L4   (batch=1): w0 0.65 · w2 0.79 · w5 0.78 · w10 0.78 (67 h/TB)
The two GPUs did NOT land close together: the B200 is 5.3x the L4 at the same batch size.
B200 sampled 12-26% util at 6.5/179 GB (data-bound, workers=5 is the knee, 10 adds
nothing — the job only had 12 cores). L4 sampled 92% util with p90 100% (compute-bound;
workers buy nothing past 2). batch=2 on B200 gave 3.93 img/s, again worse than batch=1,
confirming 39225777.

THE "5.3x PIPELINE OVERHEAD" IS NOT REAL — it is a hardware mismatch, not overhead.
The 4.11 img/s above is the B200; submit_all_flights.sh requests `--gpus=l4:1`, so the
20 production flights ran on L4 hardware. The like-for-like comparison is L4 detection-
only 0.78 img/s vs L4 full-pipeline 0.782 img/s. Checked against throughput.csv for all
20 flights: predicted seconds at 0.78 img/s vs actual is -0.3% across 682,578 s
(189.6 GPU-h actual vs 190.1 predicted). Classification + crop writing + Label Studio +
flythrough + report cost nothing measurable and there is no overhead left to profile.
The reason they are free: the whole survey produced 91 boxes >=min_score 0.85 across
533,893 images (~0.017%). Jobs 39272011 and 39272144 found ZERO detections and still
ran at 0.783/0.786 img/s — identical to every other flight. Per-flight fixed cost is
~50 s (39271997: 5616 images, 7253 s actual vs 7200 s predicted).

BUG in scripts/benchmark_inference.py gpu_ceiling(): it builds `torch.rand(batch_size,
3, patch_size, patch_size)`, i.e. ONE patch per forward call at batch_size=1, while real
inference pushes all 35 patches of an image in one pass. So the reported "ceiling" is
latency-bound on kernel launches and is not a ceiling — the B200's measured 144 patch/s
EXCEEDS its own reported 136 patch/s ceiling. The L4 "1.12 img/s equivalent" number is
the same artifact and should not be quoted. The L4 compute-bound conclusion still holds,
but it rests on the 92% mean / 100% p90 utilization, not on the ceiling figure.
Next: the lever is the GPU, not the pipeline and not predict.workers. Move production
off `--gpus=l4:1` to hpg-b200 (5.3x: ~190 GPU-h -> ~36). B200 nodes are 112 cores /
8 GPUs = 14 cores per GPU, and a process needs ~6 (workers=5 + main), so ~2 concurrent
flights per GPU and ~16 per node; at 6.5/179 GB memory is nowhere near binding. Fix
gpu_ceiling to feed batch_size * patches_per_image patches before quoting it again.
SEPARATE CONCERN, not a throughput issue: 91 detections from 3.3 TB deserves a look at
whether min_score=0.85 is too high. The cache cannot answer it — pool_predictions.csv is
written AFTER the min_score filter, so the discarded score distribution is unrecoverable
without a rerun at a lower threshold.

## 39385379 — 2026-08-13 — submit_threshold_sweep.sh — SUBMITTED
Why: re-derive predict.min_score for the checkpoint that will actually go live. The
20-flight run inherited 0.85 from a differently-calibrated model. Same-flight control on
JPG_20260202_141900: a1c5649 at cut 0.85 gave 406 boxes (score mean 0.950, max 0.998,
59% above 0.95); a09c6933/epoch16 on the same flight at cut 0.50 gave 103 boxes with
**max 0.798** — it would have returned ZERO at 0.85. On the 20 new flights it barely
clears: mean 0.883, max 0.935, 80 of 100 boxes in the single bin just above the cut.
Ben's criterion: favour recall — accept false positives so annotators are not handed a
queue that is already missing real objects.
Confirms the cache note above with the code cite: pipeline.py:448-450 states the cache
stores only boxes >= the min_score it was written at, and the same block forces
re-prediction when the current min_score is lower. All 20 min_score.txt read 0.85 and the
lowest score present anywhere is 0.85001.
Substrate instead: the 648 human-reviewed full frames of the PINNED zero-shot holdout
(JPG_20260202_141900 + JPG_20260201_134000) — 1,279 annotation rows = 1,229 real objects
plus 50 human-marked FalsePositive, all 648 frames resolving on disk. Both flights are
excluded from training for 38834235, so it is a clean holdout, and within a reviewed
frame the human marked every object including ones the detector missed — which is what
makes recall measurable at all. Unlabelled survey imagery cannot answer a recall
question; you can count boxes but never what was missed.
scripts/threshold_sweep.py forces score_thresh 0.01 (otherwise the model's own default
silently truncates the low end and every recall number below it is wrong) and sweeps
0.05-0.99 offline: box recall, precision, FP/image, image-level recall, greedy IoU
matching at 0.4. FalsePositive-labelled frames are excluded from both the positive set
and the FP count so they bias neither metric.
Second measurement in the same job: 2,000 random UNSCREENED frames from the same flights
-> images and boxes per 1,000 at each threshold, i.e. the annotator queue size. Needed
because the reviewed frames were themselves selected by a detector, so they
under-represent empty ocean and their precision/FP numbers are optimistic. Recall is
unaffected by that selection bias; queue cost is not.
Two checkpoints in one job: 55d29b2c/epoch08 (job 38834235, best val_cls 0.01369, the
candidate) and a09c6933/epoch16 (the incumbent in boem_config). batch_size=1, workers=5.
Submitted to hpg-b200 rather than l4 per the entry above.
Result: **COMPLETED, 27m22s.** 648 labelled frames / 1,229 objects, 2,000-frame unscreened
queue sample, greedy IoU 0.4. JSON in /blue/ewhite/b.weinstein/BOEM/threshold_sweep_*.json.

a09c6933/epoch16 (the incumbent, raw score range 0.0100-0.9310):
   thresh  box recall   prec   FP/img  img recall  queue img/1k  queue box/1k
     0.05      67.8%   31.6%    2.78      100.0%        379.5        5144.0
     0.10      67.0%   60.6%    0.83      100.0%        201.5         923.0
     0.15      66.1%   70.7%    0.52       99.8%        112.0         290.0
     0.20      65.0%   74.7%    0.42       99.0%         51.0         104.0
     0.30      63.0%   78.4%    0.33       97.8%         15.5          26.5   <- CHOSEN
     0.50      57.9%   84.4%    0.20       94.1%          1.0           1.0
     0.85      15.9%   98.0%    0.01       29.9%          1.0           1.0   <- was live

**0.85 was discarding ~70% of occupied frames.** That is the headline; it is not a
marginal miscalibration.

**Image-level recall is the metric that matters, not box recall.** An annotator labels
every object in a frame they are handed, so a box missed inside a QUEUED frame is
recovered for free — only a frame that is never queued is truly lost. Box recall is the
wrong yardstick for a review-queue threshold.

**Box recall ceilings at 67.8% at ANY threshold (even 0.05).** A third of ground-truth
objects are invisible to this detector no matter where the cut goes, so the "NOT REACHABLE
at any threshold" lines for the >=80/90/95/99% recall targets are a detector finding, not
a threshold one. Worth its own investigation (patch size? architecture?); min_score
cannot touch it.

**Do NOT swap to 55d29b2c/epoch08.** The 38834235 candidate has the better
val_classification (0.0137 vs 0.0163) and is WORSE on this holdout at every single
threshold — 97.8% img recall at 0.20 vs a09c6933's 99.0%, at a higher queue cost
(20.0 vs 51.0 img/1k is not a fair trade once recall is matched: 55d29b2c at 0.10 gives
65.7% box recall for 125 img/1k, where a09c6933 at 0.15 gives 66.1% for 112). The
three-retrains-stale pointer turns out to be the correct one — val_cls was misleading.
Caveat on the queue columns: they come from Feb Gulf frames and the July imagery is much
sparser (91 boxes >=0.85 across 533,876 images, below the 2,000-frame sample's 1-per-1,000
resolution floor), so treat them as upper bounds. Everything at/below thresh 0.50 in those
two columns is at the sample's resolution limit and should not be read precisely.
Next: DONE — see the 2026-08-14 config entry below.

## (no job) — 2026-08-14 — threshold recalibration: three gates, not one
Why: act on 39385379. Chose **0.30** (97.8% image recall, 78.4% precision, ~15.5 img/1k)
rather than the more permissive 0.15/0.20 — deliberately trading ~1-2 points of image
recall for a queue 3-7x smaller.
There turned out to be THREE independent detection gates, and lowering only the obvious
one would have re-predicted the whole 3.45 TB survey and then filtered every new box back
out before it reached a human:
  predict.min_score                    0.85 -> 0.30   boem_config.yaml
  human_review.min_detection_score     0.85 -> 0.30   active_learning.py:161
  active_learning.min_detection_score  0.80 -> 0.30   starved the TRAINING queue; the
                                                      survey yielded 91 boxes >= 0.85
The third one was not in the original plan and is easy to miss — it lives in the
active_learning block, is spelled the same as the human_review key, and had a different
value (0.8, not 0.85). Grep for `min_detection_score` before changing a threshold again.
The chosen value is now recorded NEXT TO the checkpoint hash in boem_config.yaml with the
full sweep table inline, since that missing pairing is exactly what broke here.
Per-flight Label Studio upload is capped regardless of threshold: active_learning.n_images
100 + active_testing.n_images 1 + human_review.n 30 = <=131 images/flight, <=2,620 across
20 flights. Lowering the threshold does NOT flood Label Studio; it means those ~131 slots
are drawn from a pool that actually has something in it.
Note pipeline.py:638 takes `.head(human_review.n)` after sorting by DETECTION score
descending, so the review queue still skews to the confident end of the 0.30-0.95 range.
Verified: hydra resolves all three to 0.3 and both checkpoints exist on disk.
Committed 6461c64 on branch review-band-and-202607-run.

## 39396376-39396399 (20 jobs) — 2026-08-14 09:4x — submit_all_flights.sh — SUBMITTED
Why: re-run the 20 JPG_202607* flights (533,876 images, 3.45 TB) at the recalibrated
min_score 0.30. The 2026-08-12 pass at 0.85 returned 91 boxes across the entire survey and
two flights (39272011, 39272144) returned literally zero — that was the threshold, not the
imagery.
Cache: no manual cleanup needed. All 20 .prediction_cache/min_score.txt read 0.85 and
pipeline.py:449-459 force re-prediction whenever the current min_score is BELOW the cached
one, so this is automatically a full re-predict. (Verified before submitting.)
Annotations were pulled ONCE beforehand (scripts/download_annotations.py: 154 train rows /
1 image, 390 review rows / 218 images; validation none) and all 20 jobs run with
check_annotations=False, per the 08-12 fan-out gotcha where 7 concurrent jobs ate each
other's Label Studio queue. download_annotations.py does not delete server-side, so
nothing was consumed. 71 new CSVs mirrored to annotations_backup/ and committed.
HARDWARE — stayed on L4 despite the measured 5.3x B200 advantage. hpg-b200 was 85% drained
at submit time (51 nodes `drain` with "Kill task failed", 538 jobs pending, 14 running,
**0 free B200 GPUs**) against **101 free L4 GPUs** on hpg-turin. submit_all_flights.sh now
takes a `--b200` flag instead of hardcoding the partition, so this is a one-flag change
when b200 recovers; check `sinfo -p hpg-b200` first. Expect ~190 GPU-h again on L4 vs ~36
on B200.
Result: **ALL 20 COMPLETED** by 2026-08-15 12:49 (longest JPG_20260710_163500, 21.8h).
Note the job IDs are NOT contiguous: 39396384/385/391/398 belong to other users. The 20
BOEM jobs are 39396376-383, 386-390, 392-397, 399.
**41,694 boxes across 19,080 images (3.57% of 533,876 frames), up from 91.** No flight
returned zero; JPG_20260713_141400 went 0 -> 1,025. Runtime was unchanged despite ~458x
more boxes (192.0 GPU-h vs 189.6 on 08-12), confirming the 08-12 finding that
classification + crop writing cost nothing measurable — the workload is decode+I/O bound.

**THE 0.30 NEVER TOOK EFFECT — the live cut is 0.40.** Lowest score anywhere in the survey
is 0.400001 and the (0.30, 0.40] bin is empty across all 20 caches. Cause: the checkpoint
a09c6933/epoch16 carries `score_thresh: 0.4` in its saved hyper_parameters, and
`src/detection.py:load()` uses `main.deepforest.load_from_checkpoint()`, which restores
that config — so the RetinaNet head never emits a box below 0.4 and `predict.min_score=0.3`
is a no-op below it. This is exactly the trap scripts/threshold_sweep.py:104-114 guards
against by forcing `m.model.score_thresh = floor`; the production load path does not.
Cost per the 39385379 sweep: image recall 96.6% at 0.40 vs 97.8% at 0.30 (box recall 60.8%
vs 63.0%). Real but small — do NOT re-run 3.45 TB for it alone; fix the load path and pick
it up on the next pass. There are now FOUR gates, not the three logged on 08-14.

Label Studio (live API read 2026-08-17): 633 tasks from this run — 490 review, 107 train,
36 validation. 19 of 20 flights contributed a review batch (<=30 each).

**JPG_20260711_141200 (39396382) exited rc=1 but SLURM says COMPLETED.** The sbatch wrapper
records `$?` to throughput.csv and keeps going, so the failure is invisible in sacct — read
the rc column. `paramiko.ssh_exception.SSHException: Server connection dropped` at
label_studio.py:545 (`sftp_client.put`) after 30 of its images; the retry loop there only
catches EOFError, not SSHException. Predictions are safe (2,584 boxes cached), but the
flight contributed 0 train (of 42) and 0 review (of 30) tasks — only 1 validation task
landed. Re-upload only; nothing needs recomputing.

**First human review is 34 FalsePositive vs 3 Object** across the 30 annotated review tasks
(29 from JPG_20260710_155800, 1 from JPG_20260711_090800). Those annotations are still
server-side only — they postdate the 08-14 pull and are NOT yet in annotations_backup/.
Caveat: the review band is by construction the classifier's uncertain slice, so a high FP
rate there is expected and does not directly indict the 93% auto-accepted bucket — but that
bucket (38,769 boxes) has had zero human checking, and the species counts all come from it.
Two flights (JPG_20260712_113200, JPG_20260712_100400) hold 25,280 of the 41,694 boxes;
their detections are ~20-25px and cluster on bright specks in chop that are hard to
separate from whitecaps by eye.
Next: (1) pull the 30 new review annotations and back them up; (2) re-upload
JPG_20260711_141200 and catch SSHException in upload_images' retry loop; (3) fix
detection.py:load() to override score_thresh from predict.min_score; (4) get review
coverage across more flights + spot-check the auto-accepted bucket before anyone quotes
these as counts.
Summary written up at https://claude.ai/code/artifact/cdea0c3f-0f0e-40de-a778-82d522c30b6a

## 39551409, 39553349, 39555477 — 2026-08-17 — classifier confusion matrix (56e8585)
Why: the 20-flight JPG_202607* survey reports 50.3% Somateria mollissima (20,979 of 41,694
boxes) and 88.4% cold-water North Atlantic species, in a **Gulf of Mexico** survey where
none of them occur. Hypothesis under test was that eider is absorbing misclassified
Morus bassanus. Needed the classifier's own val-set confusion matrix to check.
First two submissions failed fast: `CropModel.get_transform()` takes `augmentations=`,
not `augment=` (39551409), and `groupby.apply(..., include_groups=False)` drops the
grouping column so `d.true` is gone inside the lambda (39553349). Third COMPLETED in
~1 min on one B200; 3,610 val crops, 70 classes.
Note `predict_step` reads a 2-tuple batch as `(images, metadata)`, so a bare ImageFolder
feeds LABELS in as metadata — scripts/classifier_confusion.py wraps it in an images-only
dataset. Harmless on this metadata-free checkpoint, a silent corruption on d8995ca8.

**The gannet hypothesis is wrong, and the truth is worse.** Morus->Somateria is 1/100 and
Somateria->Morus is 0/100; gannet holds 0.90 recall / 0.94 precision. The two classes
separate cleanly in-distribution. The survey's eiders are not hidden gannets.
**They are not birds.** 200px context crops of conf>0.99 Somateria show dense linear
wind-rows of foam blobs — 50+ "birds" per 400px patch. Fratercula arctica (2,336 boxes) is
a near-perfectly stereotyped artifact: a vertical pair of chromatically-fringed dots, the
same shape every time. The classifier partitions foam-blob geometry into species by
orientation and count.
Root cause is structural: **70 classes, no background/FalsePositive class.** A softmax must
name a species for every crop the detector hands it, and out-of-distribution foam lands on
the Atlantic sea ducks with saturated confidence (Somateria median score 1.000, 92.8% above
0.9). Classifier confidence is not a usable filter even in-distribution — val accuracy only
moves 0.759 -> 0.844 from score>=0 to score>=0.99.
**Detection score is the discriminator, not classification score.** On the 37 reviewed
boxes, real objects sit at det 0.71-0.89 and the 34 FalsePositives at median 0.48;
det>=0.60 keeps 3/3 real and drops 31/34 FP, where cls>=0.90 keeps 1/3 real and 2/34 FP.
Survey-wide the cold-water share falls 88.2% -> 22.0% and top-1 flips from Somateria to
Thalasseus maximus (Royal Tern, with Laughing Gull / Brown Pelican / Larus behind it — a
coherent Gulf-in-July list) once det>=0.70. 82.3% of the survey sits in det 0.40-0.50.
Two flights carry 25,280 of 41,694 boxes and 120 of them survive det>=0.70.
**Marine mammals are separately broken** and this is not foam — it is in-distribution val.
Megaptera novaeangliae precision 0.02 (82 predicted, 2 right) — it is the sink for
Delphinus delphis (recall 0.15, 46/59 -> Megaptera). Balaenoptera acutorostrata and
Eubalaena glacialis are 0.00 recall. **Tursiops truncatus, the configured
active_learning.target_label, is 0.29 recall / 0.33 precision.**
Metadata: **no 202607 captures CSVs exist anywhere** on /blue or /orange — the directory
ends at 202602 — and the JPGs carry zero EXIF, so July positions are unrecoverable without
the Globus pull. The metadata-capable checkpoint d8995ca8 is on disk and intact.
Outputs: /blue/ewhite/b.weinstein/BOEM/classifier_confusion_56e8585_matrix.csv and
_predictions.csv; annotator crop sheets in /blue/ewhite/b.weinstein/BOEM/qc_crops_202607/.
Next: (1) Globus the 202607 metadata; (2) add a background class before any recount — a
range filter alone cannot fix a detector that emits foam; (3) do NOT quote species counts
from this run.

## (no job) — 2026-08-17 — reconciling the 0.85 finding with the foam finding
The two are not in conflict and the distinction is easy to lose: `predict.min_score` gates
the DETECTION score (`score`), while the 0.99/1.00 confidences in the eider write-up are
CLASSIFICATION scores (`cropmodel_score`). Across the survey they correlate at **0.0085** —
detection median 0.441 / max 0.935, classification median 0.9994. The detector barely firing
and the classifier being certain are simultaneously true because the classifier never sees
the detection score and has no class with which to reject a crop.
The 08-12 result stands: at detection >= 0.85 this same 0.30 rerun yields 100 boxes across
533,876 frames (vs the 91 counted then), and they are mostly REAL — 76 Thalasseus maximus
plus Leucophaeus atricilla, Pelecanus occidentalis, Larus argentatus/delawarensis. 0.85 was a
high-precision, near-zero-recall corner, not a garbage filter.
**What did not transfer was the calibration substrate.** Measured at a common 0.50 floor:
  Feb holdout (JPG_20260202_141900 + JPG_20260201_134000)   79.1% of boxes >= 0.85, median 0.946
  July survey (20 flights)                                   1.4% of boxes >= 0.85, median 0.537
The 39385379 sweep asked "what is lost by cutting at 0.85" on imagery where four-fifths of
detections already sat above 0.85. July imagery has essentially nothing there. The Feb mix at
>=0.50 is a clean winter-Gulf list (Larus delawarensis 104, Thalasseus maximus 74, Leucophaeus
atricilla 55, Pelecanus occidentalis 53) including 21 Morus bassanus, which are CORRECT for the
Gulf in February. Cold-water share 20.5% Feb vs 81.9% July.
Lowering the threshold did not cause the foam problem, it revealed it — the defect is the
missing background class and is orthogonal to the cut. Returning to 0.85 would re-hide it and
discard the real birds. The 08-14 entry's caveat correctly flagged the Feb queue columns as
upper bounds, but framed it as queue SIZE; precision was the part that did not survive the move.
Actual misstep: 190 GPU-h committed to 3.45 TB on a February calibration with no spot-check of
a few hundred July frames at the new cut. Do that before the next re-predict.

## (no job) — 2026-08-17 — the 19 Morus bassanus boxes independently validate the det gate
Pulled crops for all 19 survey Morus bassanus boxes (the class the original gannet hypothesis
was about). **Eight are unmistakable birds in flight** — long pointed wings, slender body,
shadow on the water. Eleven are foam. The eight real ones are EXACTLY the eight with detection
score >= 0.65 (range 0.664-0.831); all eleven foam crops fall below (0.400-0.573). No exceptions
either way. This class played no part in deriving the 0.60-0.70 gate from the 37 reviewed boxes,
so it is independent confirmation on a held-out class.
The real birds are probably not gannets — H-CAST calls them Sterna hirundo / Thalasseus maximus,
and terns are what belongs in Gulf water in July. Species label still wrong, but there is a real
bird underneath, which was never true of the eiders.
Share of each class clearing detection 0.65 separates real species from foam artifacts cleanly:
  Thalasseus maximus     218 boxes  median det 0.812   82.1% >= 0.65
  Morus bassanus          19        median det 0.515   42.1%
  Pelecanus occidentalis 141        median det 0.479   16.3%
  Leucophaeus atricilla  464        median det 0.447    4.7%
  Somateria mollissima 20,979       median det 0.442    0.5%
  Clangula hyemalis     7,717       median det 0.438    0.4%
  Fratercula arctica    2,336       median det 0.435    0.1%
Royal Tern behaves like a real species; the three dominant classes behave like nothing at all.
This per-class ">= 0.65 share" is a cheap screening statistic worth computing on any future run
before anyone reads the species table.
Crop sheet: /blue/ewhite/b.weinstein/BOEM/qc_crops_202607/Morus_bassanus.png

## 39613239 — 2026-08-18 — classifier retrain adding a sea turtle class
**Why:** No turtle class existed despite turtles being common in the annotations. Cause is the
two-word (binomial) label filter in `filter_annotations` / `USGS_classification.py`: sea turtles
are annotated at family/order rank — `Cheloniidae`, `Testudines`, `Chelonioidea`, `Dermochelyidae`
— which are single words, so every one of them was silently dropped before the >25-per-class
filter ever ran. The explicit drop list (`"Turtle"`, `"Reptile"`) removed the rest. The only
turtle labels that were binomial (`Dermochelys coriacea` 16 crops, `Caretta caretta` 2,
`Lepidochelys kempii` 2) were then too rare to clear >25.
Species-level common names DO exist in the AWS manifests in quantity (`Loggerhead Turtle` 3,241,
`Kemp's Ridley Turtle` 762) but every one is a Tallgrass/Normandeau MACHINE prediction — the
`source.startswith("private.")` human filter in prepare_USGS correctly drops them. Human-reviewed
turtle rows are family/order rank only.
**Change:** `TURTLE_LABELS` / `map_turtle_labels()` in `src/classification.py` collapse all turtle
taxa (both taxonomic and common-name forms) onto one two-word class `Chelonioidea sp`, applied
BEFORE the >25 and two-word filters in `filter_annotations`, `scripts/USGS_classification.py`, and
both filter sites in `src/pipeline_evaluation.py` so eval scores the class it trains.
`Reptilia`/`Reptile` deliberately NOT mapped in — class-rank catch-all, not a turtle ID (487 crops
left on the table; one-line change if wanted).
**Pool check (dry run of the real filter chain):** 3,081 raw turtle crop rows in
`/blue/ewhite/b.weinstein/BOEM/training/crops` (Testudines 1,590 + Cheloniidae 1,356 + Chelonioidea
80 + Caretta 18 + Dermochelyidae 15 + binomials 22); **1,826 survive `filter_annotations`** across
1,638 parent images. The ~40% loss is the pre-existing `xmin/ymin != 0` rule dropping boxes on a
patch edge, and applies to every class. 1,638 parents is far above the min_test_images=5 threshold,
so the class will not be dropped by `train_test_split_by_image`.
**Config:** unchanged from the previous run (`use_metadata=False`, expand=30, 45 epochs, lr 1e-5,
batch 96) so the turtle class is the only variable vs the 56e8585 baseline (67 classes).
**Next:** expect 68 classes. Check the `[turtles]` line in the log for the relabel count, then read
turtle precision/recall off the Comet confusion matrix — the class lumps hardshells and leatherbacks
together, so confusion with Mola mola (similar size/shape from altitude) is the thing to look for.

## 39614374 — 2026-08-18 — submit_USGS_hierarchical.sh — COMPLETED
Why: user asked to refresh the hierarchical (H-CAST family/genus/species) model, using the same
new annotations (including the new turtle class) that motivated 39613239's flat CropModel retrain.
39613239 was still RUNNING (mid-45-epoch) at submit time, but that's fine here: `USGS_classification.py`
writes `usgs_train_split.csv`/`usgs_val_split.csv` to `checkpoint_dir/buffer_30/<comet_id>/` *before*
`train()` is called (scripts/USGS_classification.py:347-351), so the split for the turtle-inclusive
run was already final and on disk (`buffer_30/a3dc30a085f5442393736ecd96b564c5/`, written 09:44,
54,765 train rows, 1,647 of them `Chelonioidea sp`) — no need to wait for training/checkpoint to finish.
**Found and fixed a bug before submitting**: `scripts/USGS_hierarchical.py` builds its label vocabulary
by matching split-CSV labels against `taxonomy.json` species leaves (`taxonomy_hier.py: _walk_species`
only returns rank=="Species" nodes). `Chelonioidea sp` is a synthetic label invented by
`src/classification.py`'s turtle fix (real taxonomy has no such scientificName), so it silently failed
to match and every turtle crop would have been dropped from the hierarchical train/val sets — the exact
same silent-loss bug 39613239 just fixed for CropModel, reappearing in the parallel pipeline. Fixed in
`scripts/USGS_hierarchical.py` (uncommitted): after `load_taxonomy_restricted_to_species`, if
`TURTLE_CLASS` ("Chelonioidea sp") is in the discovered labels but missing from `name_to_ids`, assign it
a fresh id at every level (species/genus/family) rather than dropping it. Checked the ancestor-extension
path (`_build_hierarchical_train_with_ancestors`, only active because `--annotations-dir` is passed) too:
it re-reads raw annotation CSVs and only 20 raw two-word turtle rows exist there (mostly binomials like
`Caretta caretta`), all far below the >25-per-class filter, so that path was already a non-issue and
was left alone.
Submitted with `BOEM_HIER_SPLIT_DIR` pinned explicitly to `buffer_30/a3dc30a085f5442393736ecd96b564c5`
(rather than relying on the script's auto-discover-newest-split logic) because an unrelated second
classification job (39613593, `submit_USGS_classification.sh`, submitted 09:43:42 by a separate,
unexplained invocation) was also queued on hpg-b200 at submit time; pinning avoids the hierarchical
run silently picking up whatever split that job writes if it finishes first.
Result: **COMPLETED rc=0 at 2026-08-20 04:01:10, elapsed 1-17:40:41 — ran its full 100-epoch
budget (`--epochs 100` in submit_USGS_hierarchical.sh:52, not visible in the log itself).
Best Species@1 76.72 (epoch 96); final epoch 99 Species@1 76.44, Species@5 92.46, Genus@1 82.21,
Family@1 89.09.** Still improving slowly at the cap — the last 10 epochs move 75.4-76.7, so more
epochs would buy little but the curve had not flattened. Checkpoint (86.9 MB) written to
/blue/ewhite/b.weinstein/src/BOEM/output/usgs_hier/best_checkpoint.pth at 02:59, consistent with
the epoch-96 best. Log /home/b.weinstein/logs/classification_hier_BOEM39614374.out;
.err is warnings only (the amp FutureWarning, DeiT registry overwrites, a DtypeWarning on the
annotation-CSV concat) — no errors.
**Comparable to the flat CropModel it shares a val split with:** a3dc30a0 val accuracy 0.756
vs Species@1 0.767 here, on the identical 3,621-crop val set. The hierarchy buys ~1 point at
species and adds usable genus/family heads; it does not change the species-level picture.
Train set is much larger because of ancestor extension (176,338 rows vs 54,765) — the extra
121,808 rows carry only family/genus labels.
**The turtle fix landed as designed** (this was the open verification): the log's first lines are
`[hierarchical] added synthetic taxonomy entry for 'Chelonioidea sp' (species_id=67)` and
`Hierarchy sizes: species=68 genus=49 family=18`, i.e. +1 at every level.
**Turtle species-head accuracy is NOT answerable from this log** — `USGS_hierarchical.py` prints
only aggregate Species@1/@5, Genus@1, Family@1 per epoch, no per-class breakdown and no confusion
matrix. Getting it needs a separate eval pass over `best_checkpoint.pth` against
`buffer_30/a3dc30a085f5442393736ecd96b564c5/usgs_val_split.csv`.
Earlier snapshot (kept for the trajectory): at 2026-08-19 14:00, 63 epochs done,
val Species@1 69.21, Species@5 90.42, Genus@1 74.59, Family@1 83.84 — so the last 37 epochs
added ~7.5 points at species.
Next: (1) run a per-class eval over `output/usgs_hier/best_checkpoint.pth` to read turtle
species-head accuracy — family/genus heads are meaningless for this synthetic class since it
isn't a real taxon, only the species-level "is it a turtle" signal is informative; (2) decide
whether the hierarchical model is worth adopting at all given it matches the flat CropModel at
species level — its value would be the genus/family heads for the n<30 large-whale classes that
39696287 showed cannot support species-level prediction; (3) the pipeline DOES already consume an H-CAST model
(`src/pipeline.py:494-506` -> `active_learning.generate_pool_predictions` -> `hierarchical.classify_dataframe`),
but `boem_conf/hierarchical/hierarchical.yaml` still points at the Dec-2025
`output/usgs_hvit_c2f_b128/best_checkpoint.pth` (37/30/14 heads, epoch 278), NOT this run.
Swapping in `output/usgs_hier/best_checkpoint.pth` (68/49/18) ALSO requires a new `label_csv`:
`output/species.csv` has exactly 37 species rows matching the old head, so against a 68-wide head
every index >= 37 falls through `species_numeric_to_label.get()` to a literal `species_<int>`
string. Build the CSV from `scripts/taxonomy_hier.py` ordering (sorted-alphabetical 0-based over
the species present in the split) plus `Chelonioidea sp` appended at species_id=67.

## 39696287 — 2026-08-19 — confusion matrix on the NEAQ-free classifier (a3dc30a0)
Why: 56e8585 had Megaptera novaeangliae at precision 0.02 (82 predicted, 2 right) acting as
the sink for Delphinus delphis (recall 0.15). Standing hypothesis was that NEAQ — boat/
variable-distance imagery mixed into fixed-altitude aerial surveys — gave the classifier crop
scale as a shortcut for species identity. `scripts/USGS_classification.py` now drops `NEAQ_*`
crop CSVs (`UBFAI_CROPS_EXCLUDE_NEAQ_PREFIX`, committed in 5080197), so a3dc30a0/39613239 is
the first NEAQ-free checkpoint and tests it directly. Parameterised
`scripts/classifier_confusion.py` to take a comet id and added crop-pixel-size, NEAQ-source,
and cetacean blocks; added `submit_classifier_confusion.sh`.

**The hypothesis is right, and the old number was almost entirely a NEAQ artifact.**
Re-reading the 56e8585 predictions CSV by source (NEAQ_* basename vs not):
  - 70 of 3,610 val crops were NEAQ, at **7.1% accuracy** vs 77.3% for BOEM crops.
  - Delphinus recall splits **0/48 NEAQ vs 9/11 BOEM (0.82)**. The headline 0.15 was one
    parent image, NEAQ_20220812_00005, contributing 48 of the 59 val crops.
  - 46 of the 82 Megaptera predictions were NEAQ Delphinus; 55 of 82 were NEAQ crops of
    some class. Strip NEAQ and the "Megaptera sink" is two-thirds gone by construction.

**Direction of the scale effect is the opposite of how it was stated.** NEAQ dolphins are not
small boxes read as big whales — they are *large* crops: median 379px (266-584) against 158px
for BOEM dolphins, sitting squarely inside the BOEM large-whale band (median 540px). Close-range
imagery makes a dolphin fill a whale-sized box, and the classifier believed the size.

**On a3dc30a0 the whale/dolphin confusion is gone.** Megaptera predictions 82 -> **8**, and not
one cetacean row lands there except 2 genuine Balaenoptera acutorostrata (whale->whale).
Delphinus recall 0.15 -> **0.50** (5/10) and its errors are now Tursiops x4 + Fratercula x1 —
dolphin->dolphin, the confusion you would expect from a working model. Overall val accuracy is
unchanged (0.759 -> 0.756), so the exclusion cost nothing.
Crop size still tracks the real size ordering on BOEM-only data (median px): Delphinus 153,
Halichoerus 176, Phoca 176, Stenella 202, Tursiops 218 | Balaenoptera acutorostrata 383,
Megaptera 507, B. physalus 543. Size remains a legitimate cue once ground resolution is constant.

**What we traded for it.** NEAQ was carrying the large whales, and they have now collapsed to
sample sizes that cannot support a class: Megaptera train crops 29 -> 11 and **val recall 0.00**
(6 crops, top confusion Larus delawarensis x4); B. acutorostrata 0.167, B. physalus 0.200;
**Eubalaena glacialis dropped out entirely** (70 -> 69 classes, offset by the new Chelonioidea sp,
so the count reads 70 either way). Tursiops truncatus — still the configured
`active_learning.target_label` — is 0.296 recall, no better than before. So we removed a false
Megaptera *sink*, we did not gain whale detection: the model now has essentially no large-whale
capability rather than a wrong one. That is the better failure mode for survey counts, but any
right-whale/humpback work needs NEAQ back under scale-aware handling (its own model, or a
GSD-normalised crop) rather than mixed in raw.
Unrelated but unchanged from 56e8585: confidence is still not a filter (accuracy 0.756 at
score>=0, 0.831 at score>=0.99), and the missing background/FalsePositive class is untouched.
Outputs: /blue/ewhite/b.weinstein/BOEM/classifier_confusion_a3dc30a0_matrix.csv and
_predictions.csv; log /home/b.weinstein/logs/cls_confusion_39696287.out.
Next: (1) decide whether to keep declaring large-whale classes at n<30 or fold them into a
`Cetacea sp` coarse class; (2) if NEAQ returns, normalise crops by ground sample distance before
pooling; (3) the 202607 survey recount still blocks on the background class, not on this.

## 39700519 + 39700677-39700760 — 2026-08-19 — cache-only re-predict of JPG_202607* on a3dc30a0
Why: swap the classification checkpoint to the NEAQ-free a3dc30a0 (see 39696287) and refresh
the 20-flight July survey's species labels without re-running detection over 533,876 frames.
`src/pipeline.py:436` already supports exactly this: it reuses `<image_dir>/.prediction_cache`
when `detection_checkpoint.txt` matches `detection_model.checkpoint` **and** `min_score.txt`
<= `predict.min_score`, then narrows the pool to images that previously had a detection
>= min_score. All 20 July caches qualify (min_score 0.3, ckpt a09c6933/epoch16), unlike the 8
untrustworthy `imagery/` caches from 2026-08-04 that lack `min_score.txt`.
**Work saved: 19,080 of 533,876 images (3.57%)** carry a >=0.30 detection — 41,694 boxes.
Per-flight spread is wide: JPG_20260712_113200 is 21.1% of frames, JPG_20260712_145900 is 0.48%.

Config: `boem_conf/classification_model/finetune.yaml` checkpoint 56e8585 -> a3dc30a0. Both are
70 classes so nothing downstream changes shape, but the class LIST differs (Eubalaena out,
Chelonioidea sp in). `detection_model.checkpoint` deliberately untouched — changing it would
invalidate every cache and force the full 190 GPU-h pass again.
Added `--extra "<hydra overrides>"` to `submit_all_flights.sh` plus a CACHE-ONLY RE-PREDICT
block in its header documenting the invocation. Overrides used:
`active_learning.n_images=0 active_testing.n_images=0 human_review.n=0 flythrough_video.enabled=False`
  - The three n=0 gates leave train/validation/review image lists empty, so all three
    `annotator.upload()` calls are skipped. Without them this run would have pushed ~2,600 new
    tasks into the shared Label Studio project (100 train + 1 val + 30 review per flight).
  - flythrough off because `generate_flythrough` globs the WHOLE flight and decodes every 8th
    frame — a full-flight pass, which is the cost we are avoiding. The 20 existing videos are
    unchanged; regenerate later from the refreshed cache (the script falls back to reading
    `.prediction_cache/pool_predictions.csv` when `predictions=None`).

**Backed up all 20 pre-existing caches first** to
/blue/ewhite/b.weinstein/BOEM/prediction_cache_backup_56e8585_20260819/ (41,694 boxes, 6.2 MB),
because the run REWRITES `pool_predictions.csv` in place and the survey's published species
counts came from the 56e8585 version.

Smoke test 39700519 (JPG_20260712_092800, the smallest) COMPLETED in **1m51s**:
"running detection+classification on 58 images ... instead of 13911", then 58 images / 62 boxes
out — same box count as the cached run, detection scores identical to 1.5e-3 (GPU nondeterminism),
and "No images to upload" for all three instances. 16 of 60 matched boxes changed species label;
3 became the new Chelonioidea sp.
Then fanned out all 20 flights on hpg-b200.
**Scheduling note worth reusing:** submitted at `--time 08:00:00` they all sat PENDING behind a
274-deep queue with start estimates 10-14 h out. These jobs need ~2-30 min, and an 8 h request
makes them effectively unbackfillable. `scontrol update jobid=<id> TimeLimit=02:00:00` on the
pending jobs (no cancel needed) pulled the earliest estimate from 23:52 to 15:45. Submit
cache-only reruns at a realistic wall time.
Result: **all 21 jobs COMPLETED, rc=0, no errors.** Every flight logged "Using prediction cache"
and "No images to upload" x3. **6.2 GPU-h against the 189.6 GPU-h the original pass cost** —
e.g. JPG_20260710_163500 21.81h -> 0.19h. The two big flights (JPG_20260712_100400,
JPG_20260712_113200) took 1h45m each, so the 2h TimeLimit was closer than it looked; use 3h next
time. Box totals are stable: 41,694 -> 41,739 (+0.1%), 19,080 -> 19,008 images, drift only from
GPU nondeterminism at the score boundary.

**The whale fix transfers to real survey data**, independent of the val split:
  Megaptera novaeangliae  92 -> 8    Balaenoptera acutorostrata  29 -> 5
  Eubalaena glacialis      5 -> 0    Balaenoptera physalus        4 -> 1
**But the foam did not go away, it MOVED — and the prediction was wrong about which classes.**
  Somateria mollissima 20,979 -> 1,820   |   Chelonioidea sp        0 -> 9,699
  Gavia immer           2,635 -> 8,089   |   Clangula hyemalis  7,717 -> 10,719
  Tursiops truncatus      323 -> 1,379   |   Fratercula arctica 2,336 -> 1,978
The new sea turtle class became the single largest foam sink on its first contact with survey
imagery. "Cold-water share 79.4% -> 39.2%" is therefore a MIRAGE: the foam relabelled onto
turtles and loons, which are not on the cold-water list. Do not quote that number as progress.
The det>=0.65 screen is unchanged as expected (611 -> 608 boxes), confirming the swap did not
touch the detector — but Chelonioidea sp 58 and Tursiops truncatus 43 now appear inside the
screened set and need eyeballing before either is believed.
**Tursiops truncatus 4x-ing (323 -> 1,379) matters operationally**: it is
`active_learning.target_labels`, so it drives image selection. Its val recall is 0.296 and it was
NOT improved by the NEAQ removal.

**Latent cache trap found:** every July `min_score.txt` records 0.3, but the actual minimum score
in the CSVs is **0.4000** — `detection.py:load()` still does not override score_thresh from
`predict.min_score` (open item from the 08-14 entry). The cache-validity check
(`cached_min_score <= predict.min_score`) would therefore ACCEPT the cache for a future run at
min_score 0.30-0.40 while silently missing every box in that band. Fix score_thresh, or write the
observed floor rather than the configured one into min_score.txt.
Next: (1) pull crops for the Chelonioidea sp and Tursiops boxes that clear det>=0.65 and look at
them before anything is recounted; (2) the background/FalsePositive class remains THE blocker —
this swap redistributed the foam without reducing it; (3) fix the score_thresh/min_score.txt
mismatch before the next cached rerun.

## (no job) — 2026-08-20 — predict.min_score 0.30 -> 0.70, and score_thresh actually enforced
**Decision:** the pipeline detection gate is 0.70 everywhere. Three config gates moved together
(`predict.min_score`, `active_learning.min_detection_score`, `human_review.min_detection_score`),
as their comments have always required.

**The 0.30 gate was never real.** The July caches were stamped `min_score.txt` = 0.3 but their
actual floor was 0.4000, because `detection.load()` never overrode the `score_thresh` baked into
the checkpoint at construction (`scripts/USGS_backbone.py:154`, 0.4). So the "all detection
scores" species table everyone was reading WAS already the >=0.30 table — filtering it at the
configured gate is a no-op. Fixed two ways:
  - `detection.load(score_thresh=...)` now sets BOTH `model.score_thresh` (the live torchvision
    module, which is what predict_tile reads) and `config["score_thresh"]` (the inert dict copy).
    Setting only the latter — the previous behaviour everywhere but the sweep scripts — changes
    nothing about what the detector emits.
  - `min_score.txt` now records `max(predict.min_score, model.score_thresh)`, the floor that
    ACTUALLY applied, so a cache can never again claim coverage of a band it does not hold.

**Why 0.70 and not 0.30.** The 0.30 value came from the Feb holdout sweep (39385379), where 79.1%
of boxes already sat above 0.85; the July survey has 1.4% there. On survey imagery, detection
score is the ONLY signal that separates animals from foam:
  - 19 Morus bassanus crops: the 8 real birds are exactly the 8 with score >= 0.65 (0.664-0.831),
    all 11 foam crops fall in 0.400-0.573. No exceptions either way.
  - Share clearing 0.65 (a3dc30a0, 20 flights): Thalasseus maximus 86.7% (median det 0.811) vs
    Clangula 0.3%, Chelonioidea 0.6%, Gavia 0.5%, Somateria 2.0%, Fratercula 0.2%.
  - Classifier confidence cannot substitute: median `cropmodel_score` on the foam sinks is
    Chelonioidea 0.990, Clangula 0.994, Somateria 0.988, Tursiops 0.983. The classifier is
    maximally confident ON THE FOAM.
Pool cost on the 20-flight survey: 41,739 boxes (>=0.40) -> 7,405 (>=0.50) -> 608 (>=0.65) ->
388 (>=0.70). 98.5% of the old pool was below the only threshold that discriminates.

**The species table at the gate** (det>=0.65, 56e8585 -> a3dc30a0, 611 -> 608 boxes) is a
different document from the ungated one. Thalasseus maximus 179->170 dominates; Somateria
102->36; Larus argentatus 29->10. The classifier swap's whale fix holds AT the gate — Megaptera
10->0 and Phoca vitulina 5->0 confident boxes — but the turtle sink appears there too:
Chelonioidea 0->58 and Tursiops 25->43 inside the screened set. Those two still need eyeballing.

**Existing caches stay valid, no re-predict needed.** Every July cache holds everything >=0.4,
a superset of >=0.7, and `cached_min_score (0.3) <= 0.70` passes the validity check. `report.py`
reads `config.predict.min_score` directly, so the species table regenerates at 0.70 for free.

**Deliberately NOT moved** (asked and confirmed): `submit_seals_array.sh`,
`submit_seals_missing_metadata.sh` and `submit_neaq.sh` keep `predict.min_score=0.5`. Seal
detections peak ~0.89 even on obvious animals; NEAQ is retired and its imagery is already a
0.5-screened subset, so a higher floor there recovers nothing. `scripts/collect_screened_images.py`
MIN_SCORE stays 0.5. Recorded in the `predict.min_score` comment so it does not read as an
oversight later.
Also: `active_testing.min_score` is a DEAD key (nothing reads it); set to 0.70 and labelled.
`src/active_learning.py` fallback defaults (0.85/0.1/0.3) realigned to 0.70 — config still wins.

Tests: 43 passed, 1 skipped. `tests/test_detection.py::test_detection_preprocess_and_train` fails
on HEAD too (DeepForest API drift: `deepforest.__init__() got an unexpected keyword 'label_dict'`
at `src/detection.py:275`) — pre-existing, unrelated, still open.

## (no job) — 2026-08-20 — human_review.review_high 0.6 -> 0.99: the review band was inert
Why: the classifier is visibly overconfident (predict.min_score notes median cropmodel_score
0.98-0.99 on foam), so the question was whether `review_high` carries any information at all,
or whether the review queue is fed by accident. Answered off the existing a3dc30a0 val
predictions — /blue/ewhite/b.weinstein/BOEM/classifier_confusion_a3dc30a0_predictions.csv,
n=3,695 — plus the 20 cached July pools. No new GPU time.

**Two questions, opposite answers, and the confusion between them is what broke the band.**
LEVEL is hopeless: mean confidence 0.965 against 0.756 accuracy, **ECE 0.209**, and 80.9% of
all val crops score >= 0.99. `cropmodel_score` is not a probability and no threshold should be
read as one. RESOLUTION is fine: **AUROC(score -> correct) = 0.789**, and accuracy rises
monotonically straight through the spike — 0.51 in [0.99,0.995), 0.56, 0.66, 0.77, and 0.90 at
exactly 1.0. So the score ranks honestly; it just does all its ranking inside the top 1%.

**That is why 0.6 was doing nothing.** Below 0.99 accuracy is essentially FLAT: 0.36 at
0.6-0.7, 0.48 at 0.8-0.9, 0.49 at 0.95-0.99. Every cut in that range was separating
equally-wrong boxes from each other. The old [0.3, 0.6] band held 2.6% of val crops and
**7.0% of all errors**; on the 20-flight July survey it held **28 boxes / 27 images** against
`human_review.n=30`. The queue was not prioritised, it was whatever happened to land there —
the same failure shape as the always-empty `confident_predictions` bug from 2026-08-12, one
level up.

**0.99 chosen** as the first cut that lands where the error mass is: 19.1% of val crops,
**43.9% of all errors**, 56.1% of the reviewed batch actually wrong (**2.30x** the 24.4% base
rate). Survey pool goes 28 -> **185 boxes / 173 images** reviewed, auto-annotate 357 -> 188
boxes, and the val accuracy of the auto-annotated set (the errors we silently accept) rises
**0.767 -> 0.831**. Nothing above 0.99 buys much more: 0.999 gets 59.4% of errors but reviews
27.4% of the pool at a *lower* 2.17x lift, and would leave only 131 survey images auto-annotated.

**0.99 is a percentile, not a probability** — roughly p80 of this checkpoint's score
distribution (p10=0.892, p20=0.993, p30=0.9995, p50=1.000). It is as checkpoint-specific as
`predict.min_score` is detector-specific and must be re-derived when the classifier moves.
`scripts/classifier_confusion.py` now prints the reliability table, ECE, AUROC and the full
`review_high` sweep so the re-derivation is one job, not one analysis.

**The band widening also turns the queue sort back on.** `src/pipeline.py:654` orders the band
by DETECTION score descending, which is right (detection score is the only foam discriminator)
but was near-inert against a 27-image pool. Against 173 images it selects: queue detection
scores go 0.700-0.883 -> **0.868-0.935**, and the queue shifts off the mass classes toward
Thalasseus maximus 6 -> 15 and Morus bassanus 1 -> 5 — the two classes eyeballing has confirmed
behave like real animals at the gate.

**Caveat, and it is a real one.** The val split is all real annotated animals — there is no foam
and no background class in it, so every number above is measured on a cleaner distribution than
the survey. The 173-image figure comes from the actual survey pools and is the one to trust for
queue sizing; the 43.9% error recall is the val-set optimistic case. The missing background/
FalsePositive class remains the blocker underneath all of this (see 39696287).

Changed: `boem_conf/boem_config.yaml` human_review.review_high 0.6 -> 0.99 with the derivation
inline; `src/active_learning.py` `human_review()` default 0.6 -> 0.99 and docstring warning that
the value is a percentile, not a probability; `scripts/classifier_confusion.py` calibration +
threshold-sweep block replacing the old 5-line "does high confidence mean correct?" print.
`review_low` stays 0.3 — it is nearly inert (1 of 3,695 val crops below it, survey pool min
0.316) and the spurious-detection job it was written for now belongs to `min_detection_score`.
Next: (1) re-derive on the next classifier checkpoint before trusting the queue; (2) the honest
fix for the level miscalibration is temperature scaling on the val split, which would make
`review_high` mean something across checkpoints instead of needing a re-sweep each time.

## (no job) — 2026-08-20 — taxonomic rollup in the report: agreement decides rank
Why: reporting should inherit the hierarchical classification and roll statistics up the
taxonomic tree, rather than reporting the flat CropModel species as if it were unopposed.
**The rollup did NOT previously exist anywhere**, contrary to standing assumption. What existed
was the *predicate*, in two places, neither of which assigns a label:
  - `active_learning.crop_hcast_supported_match_or_genus_consistent` (src/active_learning.py:22) —
    "species match OR genus consistent", used as a VETO on Label Studio image selection under
    `ensemble_target_mode: match_or_genus_consistent`. Currently inert (mode defaults to `crop_only`).
  - `PipelineEvaluation._evaluate_hierarchical_metrics` (src/pipeline_evaluation.py:112) — computes
    `species_agreement` / `genus_agreement` as Comet METRICS. Numbers, not labels.
`src/report.py` set `predicted_label = cropmodel_label` unconditionally and carried hcast_* as
inert extra columns. Confirmed never implemented: `git log -S consensus_label / genus_rollup /
reported_label` all return nothing.

Implemented in `src/hierarchical.py` (`resolve_row_rank`, `resolve_taxonomic_rank`,
`summarize_taxonomic_rollup`, `load_species_to_ranks`), wired into `src/report.py`, config block
`report.taxonomic_rollup`, 10 tests in `tests/test_taxonomic_rollup.py` (all pass).
Ladder: species agree -> species | species differ, genus same -> genus | genus differs, family
same -> family | no agreement -> `unresolved` (crop label retained for traceability, rank marks it
uncountable). Missing/null hcast columns pass through at species rank, so `hierarchical.checkpoint:
null` runs are byte-identical to before. Joint confidence = min(cropmodel_score, hcast_<rank>_score),
matching `active_learning._row_min_class_confidence`. Optional `min_consensus_score` demotes one
further rank when joint confidence is below the floor (agreement sets how far up we CAN report,
confidence how far up we MUST) — default null, agreement alone.
Outputs: `consensus_label`/`consensus_rank`/`consensus_score` in both observations tables and the
shapefile (`cons_lbl`/`cons_rank`/`cons_scr`), plus a new `taxonomic_summary.csv` per flight.
The existing species-composition figures, maps and sample crops still key off `cropmodel_label` —
deliberately left alone so this change adds a view rather than silently restating published counts.

**The rollup is correct but currently not usable, and the reason is the checkpoint, not the code.**
Measured on the real JPG_20260712_113200 cache at the live det>=0.70 gate (26 boxes):
**4 species (15.4%), 5 genus (19.2%), 17 unresolved (65.4%)**. Across all 12,771 cached boxes it is
worse: 11 species, 20 genus, 95 family, **12,645 unresolved**. Crop-vs-hcast species agreement on
this flight is 0.09%. That is the wired H-CAST being a Dec-2025 37-class bird model whose
vocabulary cannot express the CropModel's top classes (no turtle, no Tursiops) — see the
39614374 entry for the checkpoint/label_csv swap this blocks on. Do NOT publish rollup counts to
collaborators until the 68-class checkpoint and a matching 68-row label CSV are wired in; until
then `unresolved` is measuring vocabulary mismatch, not genuine taxonomic uncertainty.
Next: (1) build the 68-row label CSV and swap `boem_conf/hierarchical/hierarchical.yaml`, then
re-measure the rank split on the same flight — it is the cleanest single test of whether the new
hierarchical model is worth adopting; (2) decide whether `unresolved` rows should be dropped from
abundance counts or reported as an explicit uncertainty bucket; (3) if the rollup is adopted as
the headline statistic, switch the PDF species-composition figures onto `consensus_label`.

## (no job) — 2026-08-20 — decision: 0.70 is the reporting band, 0.40 is disposable
Ben's call, explicit: **everything below det 0.70 is garbage detections; he does not want the
0.40 band preserved.** This retires the cache-overwrite objection raised against re-running the
July flights — rewriting `.prediction_cache/pool_predictions.csv` at a 0.70 floor is accepted,
and the 20 caches do NOT need backing up first (unlike the 2026-08-19 run, which backed up the
56e8585 versions to prediction_cache_backup_56e8585_20260819/).
What the rerun will actually produce, measured off the current caches:
  41,739 boxes / 19,008 images (0.40 floor)  ->  **388 boxes / 360 images** at 0.70.
Per-flight the survivors are thin — JPG_20260713_141400 keeps 2 boxes, JPG_20260711_102100 keeps 3;
the largest is JPG_20260712_100400 at 94. The taxonomic-agreement measurement will therefore rest
on 388 boxes survey-wide, which is the live reporting gate but a thin basis for characterising
model agreement. Noted, not objected to.

### Staged and waiting on the crop-geometry sweep
Decided to wait for `BOEM_hcast_expand` before touching anything. Two jobs are queued —
**39811016 (start 14:22:48) and 39811745 (start 14:27:09)**, both hpg-b200, both TimeLimit 4h.
**CORRECTION — they were NOT duplicates**, as first assumed from the identical job name and
script. They swept different checkpoints via the `BOEM_HCAST_*` env overrides and wrote to
different files: 39811016 -> the new usgs_hier model (`output/usgs_hier/expand_sweep.csv`),
39811745 -> the old usgs_hvit_c2f_b128 (`output/usgs_hvit_c2f_b128/expand_sweep.csv`). No race,
nothing to cancel. Both COMPLETED rc=0 in 6:08 and 4:17. Neither is mine (a concurrent session
owns them, along with in-flight edits to `src/hierarchical.py`).

Readiness audit for the rerun — everything except geometry is done:
  - `output/usgs_hier/best_checkpoint.pth` (68/49/18) loads clean, `nb_classes [68, 49, 18]`.
  - `output/usgs_hier/species.csv` built 13:21: 68 species / 49 genus / 18 family, index 0-67,
    with explicit `genus_index`/`family_index` columns — which `load_hcast_model` now honours
    (src/hierarchical.py:233,249), closing the positional-ordering risk flagged earlier.
    Verified: species 67 -> `Chelonioidea sp`, genus 48 -> `Chelonioidea`, family 17 -> `Chelonioidea`.
  - Crop geometry is plumbed config -> inference (`src/pipeline.py:250-252` and `506-508` pass
    expand/square/eval_crop_ratio into load/classify).
  - Rollup + `taxonomic_summary.csv` landed, 10/10 tests pass.
  - **NOT done:** `boem_conf/hierarchical/hierarchical.yaml` still points at the Dec-2025
    `usgs_hvit_c2f_b128` checkpoint and the old 37-row `output/species.csv`, and still carries the
    placeholder geometry `expand: 0 / square: false / eval_crop_ratio: null`. The sweep decides
    what those three become; the yaml's own comment predicts 30/true/0.875 but that is a reading
    of the training script, not a measurement.
Next, once the sweep lands: (1) read `output/usgs_hier/expand_sweep.csv` and take the winning
geometry; (2) swap checkpoint + label_csv + the three geometry keys in hierarchical.yaml;
(3) resubmit the 20 July flights with the documented cache-only invocation from
`submit_all_flights.sh`'s header (`--b200 --extra "active_learning.n_images=0
active_testing.n_images=0 human_review.n=0 flythrough_video.enabled=False"`), at a REALISTIC wall
time — the 08-19 lesson was that an 8h request makes these unbackfillable; ~360 images total means
minutes per flight, so 1h is generous; (4) read the rank split out of `taxonomic_summary.csv`.

## 39811016 + 39811745 — 2026-08-20 — H-CAST crop-geometry sweep — both COMPLETED
Why: H-CAST re-crops from the parent image at inference, and the geometry it uses must match the
geometry it trained on. `boem_conf/hierarchical/hierarchical.yaml` carried the historical no-op
(`expand 0 / square false / eval_crop_ratio null`) inherited from the Dec-2025 checkpoint, which
was trained outside this repo on pre-made crops. `scripts/USGS_hierarchical.py` instead pads by
--expand-pixels 30, squares, and validates at ratio 0.875. Sweep measures rather than assumes.

**New checkpoint (39811016, output/usgs_hier, 68/49/18, 3,621 val crops) — Species@1:**
    expand=30 square=true  ratio=0.875 -> **76.72**  (training-matched; best)
    expand=30 square=false ratio=0.875 ->   76.53
    expand=15 square=true  ratio=0.875 ->   75.75
    expand=60 square=true  ratio=0.875 ->   69.21   (over-expansion hurts)
    expand=0  square=true  ratio=0.875 ->   68.79
    expand=0  square=false ratio=null  -> **62.66**  (the OLD pipeline default)
76.72 reproduces 39614374's best-epoch val exactly, which is the proof that the inference path now
matches the training path. **The geometry alone is worth +14.06 points of species accuracy**, and
it was being silently thrown away on every pipeline run to date.

**Old checkpoint (39811745, usgs_hvit_c2f_b128, 37/30/14), restricted to its own 37 species
(3,621 -> 2,717 crops) — Species@1:**
    expand=60 square=false ratio=0.875 -> 29.96  (its best)
    expand=30 square=true  ratio=0.875 -> 29.74
    expand=0  square=false ratio=null  -> **12.81**  <- what the pipeline has actually been running
**This is the real explanation for the 0.09% crop-vs-hcast agreement on survey data**, not
vocabulary mismatch alone as previously concluded: the deployed hierarchical model was running at
12.8% species accuracy on an easier 37-class subset. Its genus head is worse than useless
(Genus@1 ~12-13% at every geometry, BELOW its own species accuracy — a real ordering anomaly worth
a look if that checkpoint is ever revived; it is not worth reviving on these numbers).
Best-vs-best across checkpoints is 76.72 vs 29.96 on different denominators (3,621 vs 2,717 crops,
68 vs 32 classes present), so not a clean head-to-head — but the direction is not in doubt.

Acted on it: swapped `boem_conf/hierarchical/hierarchical.yaml` to the new checkpoint +
`output/usgs_hier/species.csv` + expand 30 / square true / eval_crop_ratio 0.875, with the sweep
table inlined as the justification. Backup of the prior yaml is in the session scratchpad.
Next: measure the rollup rank split on the real 388-box 0.70 reporting set before submitting the
20 flights — running now off the cached boxes, no detection needed.

## 39811016 + 39811745 — 2026-08-20 — H-CAST inference crop geometry sweep — both COMPLETED
Why: user observed that H-CAST sees a different crop than the CropModel (its own square resize, no
`classification_model.expand` buffer), so it is not a second opinion on identical input, and predicted
a domain problem because the configured checkpoint was trained without expansion. Confirmed and worse
than stated: `output/usgs_hvit_c2f_b128/best_checkpoint.pth` (Dec 2025) has
`args.data_path=/scratch/user/u.sp270400/USGS_crops` — it was NOT trained by this repo at all, but by
an external H-CAST run on pre-made crop dirs, with no `expand_pixels` in its namespace.
**Three mismatches, not one.** Training (`HierarchicalCropDataset`) pads by `--expand-pixels`, squares
the box, then resizes at eval_crop_ratio 0.875. Inference (`InferenceCropDataset`) took the raw box,
did not square, and squashed straight to 224x224. The squaring and resize gaps were independent of
expand and applied to both checkpoints.
**The "train a new model first" step was already done**: job 39614374 (finished 08-20 02:59) trained
`output/usgs_hier/best_checkpoint.pth` via `submit_USGS_hierarchical.sh` with `--expand-pixels 30`
(the script's default since 5772341). No new training was needed to run the test.

Code: `src/hierarchical.py` — `expand_bbox_to_square` is now the canonical helper (was duplicated in
`scripts/USGS_hierarchical.py`, which now imports it so the two paths cannot drift again);
`InferenceCropDataset` takes `expand_pixels`/`square`; `_default_transform` takes `eval_crop_ratio`;
`classify_dataframe` plumbs all three. Config `expand`/`square`/`eval_crop_ratio` in
`boem_conf/hierarchical/hierarchical.yaml` wired at `src/pipeline.py:250,506`.
**Two prerequisite bugs fixed** (both would have silently corrupted the test): (1) `load_hcast_model`
assigned genus/family ids by CSV row order, which only accidentally matches a trained head — it now
honours explicit `genus_index`/`family_index` columns; (2) the new checkpoint had no usable label_csv
(`output/species.csv` is the 37-species one), so `scripts/build_hcast_label_csv.py` replays the
training vocabulary construction — produced 68/49/18, matching the checkpoint's stored `nb_classes`.

**Harness validated:** the `expand 30 / square / 0.875` row reproduces 76.72 Species@1, exactly the
best logged by training job 39614374 on the same 3,621-crop val split.

**Result 1 (39811016, new checkpoint) — expansion is the whole story, squaring is a wash at 30.**
Square effect, each expand at its own best resize: expand 0 **+6.13** (62.66->68.79), expand 15 +1.63,
expand 30 **+0.19** (76.53->76.72, ~7 crops = noise), expand 60 **-2.70** (71.91->69.21, squaring HURTS).
Mechanism is the box aspect distribution: raw boxes are elongated (median long/short 1.46, 45% >1.5),
but after +30 px per side the median aspect falls to 1.13 and only 2.5% exceed 1.5 — expansion has
already done the squaring's job, and by 60 the square only adds background.
Path from the pipeline's current setting to best: (0,noSq,squash) 62.66 -> +expand30 75.45 (**+12.79**)
-> +square 75.67 (+0.22) -> +0.875 crop 76.72 (+1.05). **+14.06 points from inference geometry alone,
no retraining.** Worst cell is (0, noSq, 0.875) at 49.07: centre-cropping a NON-square crop discards the
long axis. If no-square is ever used it must pair with the squash resize, never the centre-crop.

**Result 2 (39811745, the checkpoint the pipeline actually uses), restricted to the 32 of its 37 species
present in the split (2,717 crops): 12.81% at the current pipeline setting, 29.96% at its own best
geometry — vs 76.72% for the new model.** Its optimum is at expand **60**, not 30, consistent with the
user's domain hypothesis: trained on pre-made crops carrying more context than raw detection boxes.
**Not a label-mapping artifact** (checked, because the claim is strong): a 500-crop confusion dump at
its best geometry shows Morus bassanus recall 90.9%, Larus argentatus 71.4%, Fulmarus glacialis 63.6%,
and taxonomically coherent errors (Sterna forsteri<->S. hirundo, Larus argentatus->L. delawarensis,
Rissa tridactyla->Chroicocephalus philadelphia). A scrambled mapping would sit near chance at every
geometry and could not produce congener confusions. The model is genuinely weak, not mis-indexed;
failures are cross-order (Fratercula->Calonectris 14%, Gavia stellata->Morus 20%, Oceanites 12%),
which is the signature of domain mismatch rather than fine-grained difficulty.
Caveat: that checkpoint's Genus@1 is pinned near 12% across all 11 configs — the row-order genus
indexing described above. Only its species column is trustworthy.

`scripts/USGS_hierarchical.py` gained `--square/--no-square` and `--eval-crop-ratio` so the no-square
variant is trainable, defaults unchanged. On the +0.19 measured at expand 30, that run is NOT worth
queuing.
**NOT changed, deliberately:** `boem_conf/hierarchical/hierarchical.yaml` still points at the Dec-2025
checkpoint with `expand: 0 / square: false`, reproducing today's behaviour exactly.
Next: decide whether to swap to `output/usgs_hier/best_checkpoint.pth` +
`output/usgs_hier/species.csv` + `expand: 30 / square: true / eval_crop_ratio: 0.875`. That is a
~64-point species-accuracy change to a live pipeline stage whose `hcast_species` output feeds the
`match_or_genus_consistent` and `model-disagreement` strategies in `src/active_learning.py`, so it
needs an explicit call. Sweep CSVs: `output/usgs_hier/expand_sweep.csv`,
`output/usgs_hvit_c2f_b128/expand_sweep.csv`. Logs: /home/b.weinstein/logs/hcast_expand_sweep_3981{1016,1745}.out

## (no job) — 2026-08-20 — rollup measured on the real 388-box 0.70 reporting set
Why: settle whether the new hierarchical model makes the taxonomic rollup usable BEFORE spending
20 flight jobs. Run read-only off the 20 cached `pool_predictions.csv` at score>=0.70, re-running
only H-CAST over the existing boxes — no detection, no cache writes. (CPU login node, ~25 min;
would be ~1 min on a B200 but not worth queueing.)

                          BEFORE (37-class, old geom)      AFTER (68-class, expand30/sq/0.875)
  species                      17   ( 4.4%)                     **194  (50.0%)**
  genus                        70   (18.0%)                       17  ( 4.4%)
  family                       11   ( 2.8%)                       49  (12.6%)
  unresolved                  290   (74.7%)                      128  (33.0%)
  crop-vs-hcast species agreement   0.044                        **0.500**

**Resolved to some rank goes 25.3% -> 67.0%.** Both the checkpoint and the crop geometry changed
together, so this does not attribute the gain between them; the sweep (39811016) says geometry
alone is worth 14 points of species accuracy, so it is a large share of it.
Composition of the resolved set is consistent with everything else we know:
  - `Thalasseus maximus` is 146 of the 194 species-level records — the one class the 08-14
    threshold work found behaves like a real species (86.7% clearing 0.65, median score 0.811).
  - `Laridae` 41 at family level: gulls/terns where the two models pick different larids.
  - **`Tursiops truncatus` is 6 species-level vs 19 unresolved.** The configured
    `active_learning.target_labels` is still the class the hierarchical model least supports —
    consistent with its 0.296 val recall on the flat model. Anything driven off Tursiops
    selection should be read with that in mind.
  - `Chelonioidea sp` is down to 4 species + 1 family, from the 58 that cleared det>=0.65 in the
    08-19 run. The turtle foam sink does not survive contact with a second opinion.
Artifact: scratchpad/rollup_070_new.csv (388 rows, all consensus + hcast columns).

**Open design question, raised and NOT yet answered — do not submit the flights until it is.**
`final_predictions` (what the report is built from, pipeline.py:666-723) is the 0.70 pool PLUS the
existing human train/validation/reviewed annotations, concatenated with sentinel `score = 2.0` and
`cropmodel_score = 2.0`. Those rows carry no hcast columns, so the resolver passes them through at
species rank with the human label — correct behaviour, a human annotation must not be demoted
because a model disagrees. But it means `taxonomic_summary.csv` mixes verified records with model
predictions and averages real confidences against 2.0 sentinels, making `mean_score` meaningless.
Options put to Ben: (a) give human rows their own rank `verified`, ahead of `species`, so the
ordering verified > species > genus > family > unresolved is one honest confidence ladder;
(b) group the summary by the existing `set` column instead; (c) restrict the summary to
`set == "prediction"`. Recommended (a). The measurement above is unaffected — it ran off
pool_predictions only, which contains no human rows.

## 39825931 — 2026-08-20 — logits saved + temperature scaling on a3dc30a0
Why: `review_high=0.99` is a percentile of one checkpoint's score distribution, not a
probability, so it has to be re-swept on every retrain. Temperature scaling (Guo et al. 2017)
is the standard post-hoc fix. Question was whether it also improves the review queue.
`scripts/classifier_confusion.py` now captures raw logits, saves them, fits T, and reports
calibrated-vs-uncalibrated side by side. 1m33s on one B200.

**Logits are now persisted** — `classifier_confusion_a3dc30a0_logits.npy` (3695x70 float32,
row-aligned to `_predictions.csv`, columns in `_classes.txt`). `CropModel.predict_step`
softmaxes before returning, so the script overrides it with a logit-returning version;
recovering logits from the stored softmax afterwards is impossible because float32 saturates
(see below). Every future calibration question is answerable from this file with no GPU.

**T = 5.61.** Far outside the usual 1.5-3 for overconfident nets. ECE **0.209 -> 0.070**,
NLL **3.008 -> 1.147**, accuracy unchanged at 0.7564 (argmax is invariant to T, by
construction). The 0.99 pile-up dissolves: share >= 0.99 goes **0.809 -> 0.076**, and the
median confidence goes 1.0000 -> 0.797. The score finally uses its range.

**But it does not buy a better queue — it costs a little.** AUROC(confidence -> correct)
**0.796 -> 0.770**. Temperature is monotone in the logits but NOT in max-prob (max-prob
depends on the whole logit vector, so crops with different runner-up structure reorder), and
here that reordering is mildly harmful. At matched review budget: uncalibrated 0.99 reviews
19.1% of the pool for **43.9%** of errors at 2.30x lift; T-scaled 0.40 reviews 16.9% for
**38.2%** at 2.26x, T-scaled 0.50 reviews 24.6% for 51.1% at 2.08x. Interpolated to a common
19% budget the calibrated scale is ~2-4 points of error recall WORSE. Confirms the prediction
made when review_high moved to 0.99: temperature fixes LEVEL, not RESOLUTION.

**DECISION: T is NOT deployed to production. `review_high` stays 0.99 on the raw scale.**
Deploying it means patching the softmax inside the vendored `deepforest/model.py:610` (or
wrapping CropModel) for a threshold that would be slightly worse at triage. The portability
argument — a calibrated `review_high` meaning the same thing on the next checkpoint — is real
but untested: T has been fit on exactly one checkpoint, so there is no evidence yet that it is
stable enough to skip the sweep. Revisit after 2-3 checkpoints have a T on record. Until then
**T is a tracked diagnostic**: one number per checkpoint saying how overconfident it is, and
directly comparable across retrains in a way ECE-at-a-threshold is not.

**Margin and entropy are a dead end.** AUROC: max-prob 0.7962, logit margin (top1-top2)
0.7953, negative entropy 0.7968. No winner, differences well inside noise on n=3,695. This
closes the "a different uncertainty score might reorder the queue" idea — on this checkpoint
there is no more triage signal to extract from the logits, whatever function you apply. The
remaining lever is the model, not the score: background class, then the n<30 classes.

**Incidental find: float32 softmax saturation.** 43.2% of val crops come back as *exactly*
1.0 in float32 (float64: 4.5%), collapsing 1,598 crops into one tie group and costing
AUROC 0.7887 -> 0.7962. NOT an operational problem for `review_high=0.99` — the survey pool
is a gentler distribution (only 4.7% of all boxes and 10.6% of gated boxes hit exactly 1.0),
and the tie group is the easy end (accuracy 0.936) whereas review reads the low end. Recorded
because it makes the raw scale unusable ABOVE ~0.999: `review_high=0.9999` cannot be
implemented in float32 no matter what a sweep says.

Changed: `scripts/classifier_confusion.py` — `logit_predict_step` override, `_logits.npy` +
`_classes.txt` outputs, temperature-scaling section (fit, before/after calib table, AUROC
invariance check, calibrated review_high sweep, alternative-score comparison).
Next: (1) record T for each new checkpoint and see whether it is stable before considering
deployment; (2) the level miscalibration itself is a training artifact — label smoothing
0.05-0.1 or early-stopping on val NLL instead of val accuracy would attack the cause and,
unlike T, could actually change resolution.
UNRELATED, found while reading the training config: `fast_dev_run: True` is committed in
`boem_conf/classification_model/finetune.yaml` and flows to the Trainer via
`scripts/USGS_classification.py:385`; no `submit_*.sh` overrides it. a3dc30a0 plainly trained
properly so it was overridden by hand, but as committed the next retrain runs one batch.

## 39831139 — 2026-08-20 — 202607 re-predict on the new H-CAST checkpoint — SUBMITTED
Why: user confirmed the swap after 39811016/39811745 (see above). `boem_conf/hierarchical/hierarchical.yaml`
now points at `output/usgs_hier/best_checkpoint.pth` (job 39614374, 68/49/18, Species@1 76.72) with
`label_csv: output/usgs_hier/species.csv` and the training-matched geometry `expand: 30 / square: true /
eval_crop_ratio: 0.875`. Replaces the Dec-2025 `usgs_hvit_c2f_b128` checkpoint, which measured 12.81%
species accuracy at the geometry the pipeline had been feeding it.
Verified before submitting: hydra resolves all seven keys; `load_hcast_model` returns 68/49/18 with
**zero** unmapped `species_<int>` slots; the wrapper carries geometry 30/True/0.875.
**Ensemble alignment improved a lot**: the new label_csv can name 68 of the CropModel's 70 classes,
vs 32/70 for `output/species.csv`. The 2 it cannot are `Calonectris Puffinus` (222 train rows, a
genus-pair ambiguity label, not a real binomial) and `Columba livia` (13 rows) — neither is a species
leaf in taxonomy.json. Crops the CropModel calls those two will read as "H-CAST does not support" in
`crop_hcast_supported_match_or_genus_consistent` and as disagreement in `model-disagreement`.
Tests: tests/test_active_learning.py + test_taxonomic_rollup.py + test_classification.py, 23 passed.

Invocation: the documented cache-only re-predict from `submit_all_flights.sh`'s header, `--serial --b200`
at `--time 06:00:00`. All 20 `JPG_202607*` caches are VALID (`min_score.txt` 0.3 <= `predict.min_score`
0.7, `detection_checkpoint.txt` == the configured epoch16-val_cls0.0163.ckpt), so this is a genuine
cache-only pass. **Two different pool numbers, both real — do not confuse them.** The cached
`pool_predictions.csv` files hold 19,008 images across the 20 flights (those with a prior detection
>= the cached 0.3). The pipeline then filters at `predict.min_score` 0.7, and THAT pool is tiny: the
first two flights logged `Pool: 9 images with >=0.7 detections`. So the "~360 images total" in the
39700519 entry is the post-0.7 count and was correct; an earlier revision of this entry claimed it was
wrong, which it was not. 6 h was requested off the conservative 19,008-image reading (4.11 img/s ->
~1.3 h); observed throughput is far faster — 2 flights in ~3 min, so ~30 min for all 20. Future
cache-only 202607 passes can safely request ~1 h, which backfills much sooner (the 08-19 lesson was
that 8 h requests sit unscheduled).
Deliberately NOT included: the 8 non-202607 flights whose caches lack `min_score.txt` AND carry a stale
detector (`a1c5649615...pl`), which would force a full detection re-run over ~144,600 images and change
detections, not just species labels. Also excluded: 3 dirs with 0 jpgs. The 4 other valid-cache flights
(JPG_20241219_120500/131500/150200, min_score 0.5) were offered and not selected.
Logs: /home/b.weinstein/logs/BOEM_39831139.{out,err}

**Result: COMPLETED rc=0 at 19:02 elapsed.** All 20 flights hit the cache path
(`Using prediction cache` x20), 388 boxes >= 0.7 total. Verification over all 20 rewritten
`pool_predictions.csv`: 20/20 fresh, every row carries `hcast_species`, **0 literal `species_<int>`
placeholders** and **0 labels outside the 68-class vocabulary** — the new label_csv is in force.
**8 species the old 37-class model could not emit** now appear: Tursiops truncatus (n=22),
Pelecanus occidentalis (8), Chelonioidea sp (4), Aythya affinis (3), Anas rubripes, Ardea alba,
Branta canadensis, Puffinus griseus (1 each). Tursiops matters for
`scripts/find_tursiops_flythrough_targets.py` / `list_flights_without_tursiops.py`; Chelonioidea sp
is the turtle class from 5080197 reaching production for the first time.
Top predictions: Thalasseus maximus 189, Larus argentatus 37, Somateria mollissima 22,
Tursiops truncatus 22, Gavia immer 20, Clangula hyemalis 19, Morus bassanus 17.

**CAUTION — the cache is now narrowed.** `src/pipeline.py:563` rewrites `pool_predictions.csv` with
only the current run's rows and `:561` writes `min_score.txt` at the run's threshold. These caches went
from holding every box >= 0.3 (19,008 images) to only the >= 0.7 survivors (388 boxes), stamped 0.7.
This is self-protecting — a future run with a LOWER `predict.min_score` fails the
`cached_min_score <= predict.min_score` test and forces a full re-predict — but the cheap
"re-predict at 0.7" path is now built on a much smaller pool, and the pre-0.7 detections for these
20 flights exist only in Comet/report artifacts, not on disk.

Two pre-existing issues seen in the log, NOT introduced here and NOT fixed: (1) the report step cannot
find geospatial metadata, e.g. `/blue/ewhite/b.weinstein/BOEM/metadata_aflight_csvs/20260710_163500_captures.csv`
(non-fatal, geospatial columns end up empty); (2) counting flights by grepping the log for
`>=0.7 detections` DOUBLE-COUNTS, because that substring also appears in the
`Using prediction cache (previously had >=0.7 detections)` line — use `^Pool: [0-9]+ images with` instead.

## 39831142-39831330 (19 jobs) + 39831139 — 2026-08-20 17:15 — submit_all_flights.sh — SUBMITTED
Why: refresh the 20 July flights on the NEAQ-free 68-class hierarchical model with measured crop
geometry, so `taxonomic_summary.csv` and the consensus columns land in the per-flight reports.
Config as submitted: detection a09c6933/epoch16 (UNCHANGED — changing it invalidates every cache),
classification a3dc30a0, hierarchical `output/usgs_hier/best_checkpoint.pth` +
`output/usgs_hier/species.csv` + expand 30 / square true / eval_crop_ratio 0.875, predict.min_score
0.70. Invocation is the documented cache-only one from submit_all_flights.sh's header, `--b200`,
`--extra "active_learning.n_images=0 active_testing.n_images=0 human_review.n=0
flythrough_video.enabled=False"`, **`--time 01:00:00`** (the 08-19 lesson: 8h requests were
unbackfillable behind a 274-deep queue; ~360 images total means minutes per flight).
Cache validity confirmed live by 39831139's log: "Using prediction cache (same detection
checkpoint): running detection+classification on 9 images (previously had >=0.7 detections)
instead of 5587" — matches the 9 boxes/9 images predicted for JPG_20260710_155800.

**Human annotations are never rolled up.** Ben's call: a verified label is kept regardless of any
model prediction. Implemented as a `verified` rank ahead of species in the ladder
(`hierarchical._is_human_row`, keyed on the `set` column in {train,validation,reviewed} with the
score==2.0 sentinel as fallback), with `consensus_score` NaN so the 2.0 sentinel cannot poison
`mean_score`, and exempt from `min_consensus_score` demotion. 18/18 tests pass.

**39831139 was a `--serial` run of the ENTIRE batch, not a single flight.** First read of it was
wrong: seeing it "RUNNING JPG_20260710_155800" I took it for a one-flight duplicate and cancelled
only my matching 39831141. It is in fact the concurrent session's serial job (TimeLimit 06:00:00,
submitted 17:15:16, one job, `--serial`), and it processed all 20 flights sequentially, COMPLETED
rc=0 in **19m02s**. So my whole 20-job fan-out was redundant from the moment it was submitted, and
the other 19 were cancelled unrun. Lesson: check `grep -c 'Processing:' <log>` before concluding a
foreign BOEM job's scope — the job name is identical for serial and parallel modes.
Verified 39831139 did the real work before cancelling mine: all 20 caches rewritten (min_score.txt
now 0.7, actual floor 0.711 on the flight checked), hcast columns refreshed with the 68-class
model, and crop-vs-hcast agreement on JPG_20260712_113200 is **0.0009 -> 0.615**. It also logged
"No images to upload" x3, so nothing reached Label Studio.
Zero net GPU cost from my side; the whole survey refresh cost 19 minutes on one B200.
Result: **ALL 19 OF MINE CANCELLED, unrun and unneeded — 39831139 had already done the whole job.**
Monitor armed on all 20 job ids.
Next: on completion (1) confirm every flight logged "Using prediction cache" and a non-empty
`taxonomic_summary.csv` under <image_dir>/../reports/<flight>/; (2) aggregate the 20 summaries into
one survey-level rank split and compare against the 388-box local prediction
(species 194 / genus 17 / family 49 / unresolved 128) — they should agree closely, since the local
run used the same model, geometry and boxes; a large divergence means the pipeline path differs
from the direct path and must be explained before anything is published; (3) THEN decide whether
the PDF species-composition figures move onto consensus_label.

## 39832676 — 2026-08-20 17:5x — submit_all_flights.sh --serial — SUBMITTED
Why: **the 2026-08-20 survey refresh produced ZERO reports**, and the cause was not the model.
Every July flight in 39831139 logged `Report: could not load geospatial metadata: [Errno 2] ...
/blue/ewhite/b.weinstein/BOEM/metadata_aflight_csvs/20260710_155800_captures.csv`, so
`generate_report()` returned None at its first step (src/report.py:648-655) and no
observations table, shapefile, PDF or `taxonomic_summary.csv` was written for any flight.
**Root cause: a nested duplicate metadata directory.** `report.metadata_dir` pointed at
`/blue/ewhite/b.weinstein/BOEM/metadata_aflight_csvs`, which holds 230 `*_captures.csv` and
**zero** for 202607. The July files are one level deeper, in
`metadata_aflight_csvs/metadata_aflight_csvs/` (254 captures files, range 20201221-20260713).
The inner dir is a near-superset of the outer — the only file it lacks is
`20211201_125800_captures.csv`. Repointed `report.metadata_dir` at the inner dir (reversible,
touches no data) rather than reorganising the user's files. **These two dirs should be
consolidated properly**, and the 20211201 file carried across, before this bites again.
**One flight can never report: JPG_20260711_131000 has no capture CSV anywhere on disk**
(`find` over all of BOEM returns nothing for 20260711_131000). Its 18 boxes/18 images will be
absent from the survey rollup. Expect 19/20 reports, not 20/20 — that is not a failure.
Verified the whole report path locally before resubmitting, on JPG_20260712_113200 off its
refreshed cache: metadata loads (14,573 captures, 6464x4852), **26 of 26 boxes georeference**,
and the rollup gives species 16 / genus 2 / family 4 / unresolved 4 — 84.6% resolved, with
Thalasseus maximus 12 and Laridae 4 at family, as expected.
Submitted `--serial` this time (one job, all 20 flights) rather than a 20-way fan-out: 39831139
proved serial does the whole survey in **19m02s** off warm caches, so the fan-out only bought
queue churn. `--time 02:00:00`.
**Result: COMPLETED rc=0 at 18:21, elapsed 35m56s.** All three "Next" items are now answered.
(1) **19/20 reports, exactly as predicted.** 20/20 flights logged `Using prediction cache`, 388 boxes
>= 0.7 (identical to 39831139), and the repointed `report.metadata_dir` worked: the ONLY geospatial
failure in the whole log is the known-unfixable `20260711_131000_captures.csv`. 19 complete report sets
on disk (19 x PDF + HTML + shp/shx/dbf/prj/cpg + `taxonomic_summary.csv`, 57 csv, 127 png), all
uploaded to Comet. Zero tracebacks in the .err; its only content is per-flight Lightning GPU banners.
(2) **The pipeline rollup reconciles EXACTLY with the local 388-box prediction — no divergence to
explain.** Aggregating the 19 summaries: species 189 / unresolved 121 / family 46 / genus 14 /
**verified 3** = 373 observations. Local was species 194 / genus 17 / family 49 / unresolved 128 = 388.
The two gaps are both accounted for and neither is a discrepancy: JPG_20260711_131000 (18 boxes, no
capture CSV) is absent, and the per-rank deltas sum to precisely those 18 (5+3+3+7); the 3 `verified`
rows are human annotations the local box-only run never saw. 388 - 18 + 3 = 373. The pipeline path and
the direct path agree, so the rollup is safe to publish.
Survey composition is dominated by one species: Thalasseus maximus 141 of 192 species+verified
observations, then Larus (genus) 8, Gavia immer 6, Tursiops truncatus 6, Somateria mollissima 5,
Chelonioidea sp 4 (the turtle class, in a report for the first time).
(3) Decision on moving the PDF species-composition figures onto `consensus_label` is still open, but
now has the evidence it needed.

**BONUS — this run silently closed the "calibrated queue size is unmeasured" gap.** Temperature
scaling was already live when it launched (commit beb7001 landed 17:52, job started 17:45 off the
working tree), and the log confirms it on every flight: `[classification] temperature scaling active:
logits / 5.6136`. The 20 caches are stamped `temperature=5.6136`, and the rewritten
`pool_predictions.csv` carry calibrated scores — median `cropmodel_score` **0.398**, and only **2 of
388** boxes >= 0.99 (raw-scale share was ~81%).
**The measured calibrated review queue on survey imagery is 252 of 388 boxes / 236 of 360 images —
about 65%, not the ~24.6% / ~170 the val quantile mapping predicted.** So the val-set estimate
understates the real queue by ~2.5x: survey boxes are far less confidently classified than in-domain
val crops. `human_review.review_high: 0.50` is therefore a much wider gate in production than the val
numbers implied; the queue is still capped by `human_review.n`, and nothing was actually uploaded
("No images to upload for instance review" x20), so this is a free measurement with no side effects.
Worth revisiting whether 0.50 is the right band now that the survey-side number is known.
Next: (1) confirm 19/20 `taxonomic_summary.csv` and zero metadata failures other than
20260711_131000; (2) aggregate the 19 into a survey-level rank split and check it against the
local 388-box prediction (species 194 / genus 17 / family 49 / unresolved 128) — the local run
used the same model, geometry and boxes, so a large divergence means the pipeline path differs
from the direct path and must be explained before publishing; (3) decide on moving the PDF
species-composition figures onto consensus_label.

## (no job) — 2026-08-20 — temperature scaling DEPLOYED; every cropmodel_score threshold rescaled
Why: decided to take the interpretable/portable scale despite the measured triage cost
recorded in 39825931 (AUROC 0.796 -> 0.770). `cropmodel_score` is now a calibrated
probability everywhere in the pipeline, so `review_high` means "review anything the
classifier is worse than even odds on" instead of naming a percentile of one checkpoint.

**Where it happens.** `src/classification.apply_temperature()` binds a `forward` that divides
the logits by T before DeepForest's softmax (`deepforest/model.py:610`). Called at BOTH
CropModel load sites in `src/pipeline.py` — the `upload_full_flight` path and the main
train-or-load path, the latter placed after both branches of the if/else so a freshly TRAINED
model is scaled too. Bound to the class method rather than wrapping the previous `forward`, so
re-applying replaces rather than compounds. `temperature: null` restores raw behaviour.
Verified on a3dc30a0 (64 val crops, CPU): logits exactly divided, argmax identical on every
crop, mean score 0.943 -> 0.663, share >=0.99 0.812 -> 0.031, idempotent, rejects T<=0.

**T = 5.6136** lives in `boem_conf/classification_model/finetune.yaml` next to the checkpoint
it belongs to, on the `predict.min_score` model: paired with one checkpoint, re-derived on
every change, never inherited.

**THE DANGEROUS PART — five thresholds read cropmodel_score, and all five moved.** Changing
the scale without moving all of them is the same silent-filter failure this ledger already
records twice (the always-empty `confident_predictions`, the stale 0.85 review gate).
Mapped by val-set quantile equivalence, which is the honest method available:
| key | raw | calibrated |
| `human_review.review_low` | 0.3 | 0.05 |
| `human_review.review_high` | 0.99 | 0.50 |
| `active_learning.min_classification_score` | 0.3 | 0.07 |
| `pipeline_evaluation.classification_threshold` | 0.5 | 0.12 |
| `report.rare_species_min_score` | 0.7 | 0.21 |
`review_high` is the one exception to strict quantile-matching: the equivalent of raw 0.99 was
0.4293, and 0.50 was taken instead because it is semantically defensible and the queue is
capped by `human_review.n` anyway, so a wider pool only improves selection. At 0.50 on val:
24.6% reviewed, 51.1% of all errors caught, 2.08x lift, auto-annotated remainder at 0.842
accuracy. The list of all five is written into the `human_review` block so the coupling is
discoverable from the config rather than from this file.

**Caches are now scale-stamped.** `.prediction_cache/classifier.txt` records checkpoint +
temperature. The pipeline itself was never at risk there — it reads only the detection `score`
out of that cache and re-runs classification on the narrowed pool — but
`collect_screened_images.py`, `find_tursiops_flythrough_targets.py` and
`upload_mola_sample_to_review.py` read `cropmodel_score` straight off `pool_predictions.csv`,
and nothing distinguished a raw-scale file from a calibrated one. `.full_flight_predictions.csv`
was the genuine hazard: reused VERBATIM with no validity check of any kind, feeding Label
Studio and the flythrough video. It now carries a `.classifier` stamp and is ignored (with a
printed reason) when the checkpoint or temperature differs. **An unstamped cache is raw-scale**
— every cache on disk today predates this and will be bypassed on next run.

**Not done, and it is a real gap.** Queue sizes on the July survey CANNOT be predicted from the
existing caches. `raw -> calibrated` is not a function (max-softmax depends on the whole logit
vector), so a monotone fit over the val pairs carries a median absolute error of 0.088 and its
survey estimates are worthless — it put 12 images in the queue where the val quantile mapping
says ~170. Getting the real number needs crop logits for survey boxes, i.e. a classifier-only
re-predict over the cached detections (the 39700519 path). Until that runs, the calibrated
queue size on survey imagery is unmeasured.

**CORRECTION to the H-CAST warning first written here.** The original entry claimed the
crop/H-CAST scale mixing was a live hazard held back only by `hierarchical.checkpoint` being
unset. Both halves were wrong. `hierarchical.checkpoint` IS set
(`output/usgs_hier/best_checkpoint.pth`) and H-CAST runs on every flight. But the ensemble does
not compare confidences at all — `resolve_row_rank`'s ladder is pure LABEL comparison
(species match -> species, else genus match -> genus, else family), as are
`format_ensemble_suggestion_line` and `ensemble_target_mode: match_or_genus_consistent`.
Confidence enters in exactly two places and both are currently inactive:
  - `report.taxonomic_rollup.min_consensus_score` demotion (hierarchical.py:638-645), the only
    place joint confidence rewrites an output LABEL — set to `null`, so agreement alone decides.
  - `mean_joint_conf` (active_learning.py:408), a SECONDARY sort key after `disagreement_count`
    and only under `strategy: model-disagreement`; the active strategy is `taxonomy`.
So there is no live impact, and the scale change did not break the ensemble.

**What that review did surface is a SIXTH cropmodel_score threshold, missed in the table
above: `report.taxonomic_rollup.min_consensus_score`.** It is null today so nothing is
mis-scaled, but it is a crop-scale floor whenever it is set, for two independent reasons: a row
with no H-CAST score resolves to `_joint(crop_score)` — the crop score alone
(hierarchical.py:587) — and with H-CAST it is min(crop, hcast) where H-CAST is not
temperature-scaled. On raw scores the crop score wins that min on 17.0% of the 388 gated survey
boxes (median crop 0.981 vs H-CAST 0.629); calibrated crop scores fall into H-CAST's range, so
the min would start returning a different model's number. Exact post-calibration share is
unmeasured for the same reason the queue size is — no calibrated scores exist for survey boxes
yet. Documented inline at the key. Fix if enabled: fit a T for H-CAST, or compare on quantiles.

Tests: 67 passed, 1 skipped. Added 5 tests in `tests/test_active_learning.py` covering the
divide, argmax preservation, idempotence, T<=0 rejection, null/1.0 no-ops, and a
`human_review` band test that pins the calibrated defaults. `test_detection.py::
test_detection_preprocess_and_train` still fails on HEAD for the unrelated pre-existing
DeepForest drift (`main.deepforest(label_dict=...)`).
Next: (1) ~~classifier-only re-predict of JPG_202607* to measure the real calibrated queue~~ **DONE —
39832676 already ran calibrated. Measured: 252/388 boxes, 236/360 images, ~65% of the gated set, vs the
~24.6%/~170 the val quantile mapping predicted. The val estimate understates production by ~2.5x;
reconsider whether `review_high: 0.50` is the right band.**;
(2) record T for each future checkpoint and check whether it is stable enough that the
thresholds stop needing to move; (3) fit a T for H-CAST (or switch to quantile comparison) BEFORE
setting min_consensus_score or strategy: model-disagreement — not before an ensemble run, which
is already happening harmlessly; (4) `fast_dev_run: True` still committed in finetune.yaml.

## (no job) — 2026-08-24 — land filter trained on the first 62 Label Studio labels

Pulled the Land Screen annotations and fitted the logistic regression. **62 of the 250 uploaded
frames are annotated so far** (37 Water, 25 Land, zero Mixed, zero Unusable), so this is an early
read, not the final fit.

**The model works: cross-validated ROC-AUC 0.929, stable across 10 CV seeds (0.916-0.942).** At the
chosen operating point it dominates the hand-tuned conjunction currently in `src/land_filter.py`
on *both* axes — same 84.0% land recall, but 1/37 water frames lost instead of 7/37 (2.7% vs 18.9%).
Standardised coefficients: fine_edge -2.129, bg_frac -1.957, chroma -0.366, struct +0.091. The
struct term the hand rule leads with is doing almost nothing; the fit is carried by low fine-scale
edge energy and the absence of a single dominant background colour.

**Fixed a real defect in `scripts/fit_land_filter.py`: its headline operating point was
meaningless.** It selected the highest-recall threshold losing *zero* water frames, which is a
`max()` over the water set and therefore set by one frame. That frame pinned it at 0.930, where
**land recall is 12%** — i.e. the script recommended a threshold at which the filter does nothing,
and printed it as the answer. Replaced with a threshold chosen at a stated water-loss budget
(`WATER_LOSS_BUDGET = 0.03`), which picks **0.625: 84.0% land recall, 1/37 water lost**. The script
now also prints CV AUC, the full recall/loss curve, and the hand-tuned rule as a baseline, and
stamps `cv_auc` / `cv_land_recall` / `water_loss_budget` into `land_model.json`.

**The frame that pinned the old threshold is not a label error — it is a hard negative class the
features do not cover.** Inspected it: `C1_L3_F378_T20260710_162752_835.jpg` is turbid green
shallows with dark seagrass patches and a boat wake. Correctly labelled Water; it looks like land
to these features (many "materials", coarse structure, low fine edge). Shallow-water bottom
structure is a genuine gap, and no threshold choice fixes it — it needs a feature or more labels.

**One label IS wrong, and it costs a lot.** `C5_L1_F1034_T20260202_124404_130.jpg`
(JPG_20260202_122400) is labelled **Land** but is plainly brown chop with foam specks — water.
It is an `anchor`-band frame, so the fit weights it heavily. Correcting it:
**AUC 0.929 -> 0.971**, and zero-water-loss recall 12% -> 42%. Not corrected in the fit — the
annotation should be fixed in Label Studio rather than patched in code.

**Biggest caveat: the label set is nearly single-flight.** 23 of the 25 Land frames come from
JPG_20260710_155800 (the coastal line), and 17 of 37 Water from JPG_20260711_141200. The Dec-2024
whitecap flights — the hard negative that motivated the whole learned-filter exercise — contribute
**4 frames total**. Cross-flight generalisation is therefore unproven, and the 0.929 AUC should be
read as "separates land from water *on one coastal flight*". Spot-checked the land labels visually
(buildings, parking lots, mown grass — unambiguous).

**The filter is still not wired into the pipeline.** `src/land_filter.py` has no caller anywhere
outside its own four scripts, so no land frame is being dropped in production today. Added a
learned-inference path (`load_model`, `land_probability`, `is_land_learned`) so `land_model.json`
has a consumer at all — it previously had none — verified to match sklearn's `predict_proba` to
2.2e-16 and to recompute features from JPEG exactly. Wiring it into the detector is a separate
decision.

Tests: 67 passed, 1 skipped, unchanged. Added `tests/test_land_filter.py` (5 tests) covering the
hand-computed logistic, bounds/monotonicity, feature-order independence, scaler application, and
the per-path cache; they use a synthetic model file so they do not depend on the /blue artifact.
`test_detection.py` still fails on HEAD for the unrelated pre-existing DeepForest drift.
Next: (1) fix the JPG_20260202_122400 label in Label Studio and refit; (2) annotate the remaining
188 frames, prioritising non-coastal flights — Land is currently one flight; (3) decide whether
shallow-seagrass water needs its own feature; (4) decide where in the pipeline the filter runs.

## (no job) + 40092220 + 40098526 — 2026-08-24 — land filter: refit, and a held-out validation set

Follow-on to the entry above. Three things: the rejected annotation is out, the filter was run
over flights it has never seen, and a 400-frame correction pass is queued in Label Studio.

**Refit without the mislabelled anchor frame: CV ROC-AUC 0.929 -> 0.968**, operating point 0.610
(land recall 87.5%, 1/37 water lost; the hand-tuned rule is 87.5% at 7/37). The exclusion lives in
`scripts/fit_land_filter.py:EXCLUDE`, not in Label Studio, so a re-pull cannot silently reintroduce
it. **No new annotations have appeared since 2026-08-22 — still exactly 62 of 250 uploaded frames.**

**Infrastructure trap worth remembering: an interactive shell on this cluster gets ONE cpu.**
`nproc` = 1 and `len(os.sched_getaffinity(0))` = 1, so every `ProcessPoolExecutor(16)` in the
land-filter scripts was inert. Measured throughput was identical at 16, 32 and 64 workers
(2.3 frames/s) because it was serial the whole time. Scoring is CPU-bound at ~440 ms/frame; on 64
real cores it runs at ~118 frames/s, a 50x difference. Anything frame-parallel belongs in sbatch.
Also: job 40091435 hung with `couldn't chdir ... transport endpoint shutdown` — node c0705a-s5 had
a dead /blue mount. It sat in RUNNING producing nothing. Cancelled and resubmitted with
`--exclude=c0705a-s5`.

**Land is much rarer than the mining exercise implied: 239 of 40,000 sampled frames, 0.60%.**
And 89.7% of ALL frames sit in a tight p=0.10-0.30 band — the model is decisive about open water,
and the entire interesting region is under 2% of the data. The first pass (5000/flight, 8 flights,
job 40092220, 5m49s) was badly unbalanced: 78% of the predicted land came from two July-13 flights
(JPG_20260713_101500 at 2.30%, JPG_20260713_160300 at 1.42%), while six flights gave 4-16 frames
each. Validating on that would have reproduced the exact single-flight weakness this exercise is
meant to test. A full-depth pass over those six (job 40098526, **307,763 frames in 43m18s**) found
681 more, bringing every flight to at least 16 thinned land frames. Merged pool: 317,763 frames,
867 predicted land (0.27%), 565 after 5-frame overlap thinning.

**Uploaded 400 frames to the new `BOEM - Land Screen Validation` project (id 214) as a CORRECTION pass** —
each task pre-filled with the model's guess and p(land), inverting the no-anchoring rule of
`upload_land_project.py` on purpose so we only pay for the frames the model got wrong. Bands
(sized against measured supply, ~2/3 on the land side): land_confident p>0.85 n=120,
land_marginal 0.610-0.85 n=140, boundary_below 0.30-0.610 n=90, water_anchor <=0.30 n=50. All 8
flights represented, 29-67 each. **Precision on the two land bands is the number to read**: every
predicted-land frame that is really water is a frame the filter would have discarded, and those are
the errors that can cost an animal. The land/water ratio in this set is NOT a prevalence estimate.

**Open concern the annotation pass exists to settle: the new predicted-land frames do not look like
the training land frames.** Median struct 0.029 vs 0.041 and chroma 0.037 vs 0.049 — less
structured, less colourful — and only 25% fall inside the 5-95% envelope of the 24 labelled land
frames on all four features jointly. Either these flights hold a different KIND of land (marsh,
dune, mudflat rather than the buildings and parking lots that dominate the coastal training flight),
or a real share of them are false positives. The fit is extrapolating off its training distribution
either way.

**Also fixed:** Label Studio caps project titles at 50 characters and rejects a longer one with a
bare `400 Bad Request` and no message — the first upload attempt died there, before transferring
anything. Title shortened and a length guard added that fails with an explanation.

Verified after upload: 400 tasks, all 400 carrying a pre-filled prediction (260 Land / 140 Water),
bands and all 8 flights as intended, 0 annotations yet.

Tests: 77 passed, 1 skipped. `tests/test_land_filter.py` now has 10 tests; 5 cover band selection,
including a regression test for a bug found here — drawing the outer bands nearest-threshold-first
made `water_anchor` entirely p~=0.30 frames, i.e. not a confident-water tripwire at all. Outer bands
now draw a random spread (anchor mean p is 0.07).
Next: (1) annotate the 400 and read precision per band and per flight; (2) if precision on
`land_confident` is high but `land_marginal` is poor, the threshold moves rather than the model;
(3) the two July-13 flights were only sampled at 5000 — deep-score them if more land is wanted;
(4) still nothing in the pipeline calls the land filter.

## (no job) — 2026-08-25 — rank-10 and 90% abundance accuracy, first measurement
Why: the boss-facing report table had two empty rows with no pipeline stage behind them.
Both are now computed by `scripts/survey_metrics.py` off the existing
`classifier_confusion_a3dc30a0_predictions.csv` (3,695 val crops, a3dc30a0, overall 0.7564).
No GPU, no retrain, ~4 min of CSV reading.

**Neither split carries abundance.** `train_test_split_by_image` caps val at 100 crops/class
and `gentle_class_balance` caps train at 4x median (1896), so 27 classes sit at exactly 100 in
val — ranking anything by split counts is meaningless. Abundance had to be recovered by
re-reading the 72,329 per-image annotation CSVs under `training/crops/` with the same filters
`USGS_classification.py` applies before splitting: **241,787 crops, 78 classes**, cached to
`output/corpus_abundance.csv`. 10 of those 78 are slash-classes or rarities the split drops
(`Larus delawarensis/argentatus` at 9,372 is the big one); 68 of the model's 70 classes match.
`Aythya affinis` and `Calonectris Puffinus` have no verbatim corpus row and are excluded —
both negligible on either metric.

**Rank 10 abundance = 0.799** abundance-weighted (0.791 unweighted — the two nearly coincide
because every top-10 class is capped at exactly 100 val crops). The top 10 are 76.1% of all
231,000 labelled individuals.

**90% abundance = 0.795** abundance-weighted (0.784 macro, 0.801 pooled-crop). **22 species**
reach 90% of individuals — the cut lands at 90.5% on Branta canadensis. 2,127 val crops, so
unlike most things in this ledger it is not sample-size limited.

Both beat the 0.7564 all-class average, and the reason is the whole point of the metric:
**the other 46 species are 9.5% of individuals and average 0.499 accuracy.** The long tail is
half the class list and a tenth of the animals. Reporting a flat 70-class average understates
what the pipeline does on the animals it actually encounters and overstates what it does on
rarities.

**Weak spot inside the abundant set: `Pelecanus occidentalis` at 0.240 on 6,724 individuals** —
the largest single accuracy liability in the abundance-weighted picture, and a bigger lever
than any rare class. `Tursiops truncatus` at 0.296 is second (1,940 individuals, and only 27
val crops); it is also the configured `active_learning.target_labels`, consistent with the
0.296 val recall recorded throughout this ledger. Everything else in the 22 runs 0.63-0.99.

Caveat shared by both: accuracy is measured on the USGS val split, abundance on the labelled
corpus. Corpus abundance reflects annotation effort, not true at-sea density — the July 2026
survey itself resolved only 16 species-level taxa, 141 of 192 of them Thalasseus maximus, far
too thin to rank a top 10 from.
Next: (1) `Pelecanus occidentalis` at 0.240 is the highest-value classifier fix by a wide
margin; (2) re-run for the Refined column with `python scripts/survey_metrics.py <comet_id>`;
(3) if a survey-abundance basis is ever wanted instead of corpus abundance, it needs a
human-labelled sample of the survey itself, which does not exist yet.

## 40240876 — 2026-08-25 19:12 — submit_USGS_classification.sh — SUBMITTED
Why: First flat-classifier retrain after commit 9d2d68c fixed the two label bugs.
  "A/B" ambiguity labels now resolve to "Genus sp" instead of to the first species
  (Larus delawarensis 6,070 -> 771 crops, new Larus sp 5,301), and family-rank
  "Delphinidae" is kept as "Delphinidae sp" instead of dropped by the single-token
  filter. Cetacean training crops 342 -> 2,281. Pool 76 -> 79 classes, 73 kept
  after the parent-image split. Testing whether this closes the dolphin ->
  Larus delawarensis confusion, where a3dc30a0 scored P(Delphinidae)=0.0000 on
  11 dolphin crops it called ring-billed gull.
Result: pending
Next: on completion, re-fit temperature (scripts/classifier_confusion.py prints it;
  T is checkpoint-specific and does NOT transfer from a3dc30a0's 5.6136), then
  rerun the flat-vs-H-CAST comparison. Do not reuse a3dc30a0's min_score/temperature.

## 40241441 — 2026-08-25 19:16 — submit_compare_flat_hcast.sh — SUBMITTED
Why: User asked whether to drop the flat CropModel for H-CAST. Need one fair
  head-to-head: both models scored on the SAME a3dc30a0 val crop PNGs (flat side
  read from the saved classifier_confusion_a3dc30a0 logits, so neither model gets
  its own crop geometry), reporting species/genus/family accuracy, three ensembles,
  the disagreement head-to-head, and the Delphinidae-vs-Laridae confusion.
  Note this scores the PRE-fix a3dc30a0 checkpoint; 40240876 retrains the flat model
  with the label fixes and this should be rerun against it.
Result: FAILED (exit 1), script bug not a model result -- see 40242362.
Next: sanity check is H-CAST Species@1 ~= 76.7 (what 39614374 logged on this split).
  If it is far off, the crop geometry is wrong and the rest of the output is void.

## 40242362 — 2026-08-25 19:25 — submit_compare_flat_hcast.sh — SUBMITTED
Why: Rerun of 40241441, which FAILED (exit 1) reporting H-CAST 0.00% at every rank.
  Not a model problem: HCastWrapper.species_numeric_to_label stores names prefixed
  ("species_Alca torda") and classify_dataframe strips that in a nested helper the
  comparison script did not reuse, so zero species names matched the taxonomy and the
  shared vocabulary was empty. Script now strips the prefix and hard-fails on zero
  overlap rather than printing a 0.00% that looks like a result.
Result: COMPLETED. Sanity check passed: H-CAST 76.39 on the matched subset vs 76.72 logged
  by 39614374, so the crop geometry is right. Species@1 flat 75.64 / H-CAST 74.86;
  Family@1 flat rollup 88.71 / H-CAST native 86.63. Ensembles beat both: product
  (log-average) 78.76 species, 91.88 family. Head to head on the 899 disagreements:
  flat right 301, H-CAST right 272, both wrong 326 -- near a coin flip, neither dominates.
Next: superseded by 40242586, which adds error concentration and ensemble cetacean numbers.

## 40242586 — 2026-08-25 19:27 — submit_compare_flat_hcast.sh — SUBMITTED
Why: 40242362 COMPLETED and gave the head-to-head (flat 75.64 / H-CAST 74.86 Species@1,
  product ensemble 78.76; cetaceans 32/63 vs 39/63 right). Two numbers were missing for the
  "should we switch to hierarchical" decision: how much of the flat model's error is
  concentrated in the disagreement bucket (i.e. is disagreement worth routing to review),
  and what the ensemble does on the Delphinidae/Laridae confusion specifically.
Result: COMPLETED. Disagreement is a strong review trigger: flat is 89.2% accurate where the
  models agree and 33.5% where they disagree, so 66% of all flat errors (598/900) sit in the
  24% of crops that disagree. On cetaceans the ensemble does NOT inherit H-CAST's advantage:
  of 63 cetacean crops, right/->Laridae is flat 32/16, H-CAST 39/3, product ensemble 35/15.
  The flat model's overconfidence (P(Delphinidae)=0.0000 on the crops it calls ring-billed
  gull) dominates the product, so ensembling raises the global number but does not fix the
  dolphin/gull error. H-CAST's family head is the only thing that does.
Next: this closes the comparison against the PRE-fix a3dc30a0. Rerun once 40240876's
  2b27e044 checkpoint lands to see how much the label fixes close the gap on their own.

## 40263760 — 2026-08-26 01:26 — submit_classifier_confusion.sh 2b27e044 — SUBMITTED
Why: 40240876 COMPLETED (3h48m), micro-average val accuracy 0.7815 vs a3dc30a0's 0.7564,
  so the two label fixes are worth +2.5 points on their own. Need the val logits, the
  confusion matrix and a re-fitted temperature for the new checkpoint before it can be
  wired in or compared. 'Delphinidae sp' class accuracy is 0.95, but Delphinus delphis and
  Stenella frontalis both fell to 0.0 and Tursiops truncatus to 0.28 -- the indeterminate
  class is absorbing the species-rank dolphins, which is the tradeoff flagged when it was
  added. Confirm that in the matrix.
Result: COMPLETED. **New temperature T=4.4613** (a3dc30a0's was 5.6136 -- does not transfer).
  Overall val accuracy 0.7815 on 3,964 crops, 73 classes.
  The label fixes largely solved the dolphin/gull confusion on their own, WITHOUT any
  ensemble or H-CAST change. True species-rank dolphin crops:
                        predicted some dolphin   predicted a GULL   exact species
    a3dc30a0 (46 crops)      25 (54%)                11 (24%)            14
    2b27e044 (39 crops)      33 (85%)                 1 (3%)              5
  Of 100 true 'Delphinidae sp' crops, 98 are predicted as some dolphin and ZERO as a gull.
  Larus delawarensis is no longer an attractor: 45 predictions against 45 true (precision
  0.76, was 0.45 on 143 predictions against 100 true), and it now pulls in only other
  gulls/terns -- no dolphins, no whales.
  ACCEPTED COST: the indeterminate class absorbs the species-rank dolphins. Delphinus
  delphis recall 0.0 (16/16 -> Delphinidae sp), Stenella frontalis 0.0, Tursiops truncatus
  0.278 (8/18 -> Delphinidae sp). For a survey that is the right trade -- "dolphin, species
  indeterminate" is a true record where "ring-billed gull" was a false one -- but it means
  species-rank cetacean counts from this checkpoint are not comparable to a3dc30a0's.
Next: every cropmodel_score threshold must be refitted to T=4.4613 before this checkpoint is
  wired in (human_review.review_low/review_high, active_learning.min_classification_score,
  pipeline_evaluation.classification_threshold, report.rare_species_min_score).

## 40263761 — 2026-08-26 01:26 — submit_USGS_hierarchical.sh — SUBMITTED
Why: H-CAST must be retrained on the 2b27e044 split before any flat-vs-H-CAST comparison
  against the new checkpoint is valid. The wired H-CAST (39614374) trained on a3dc30a0's
  split, whose val crops are not disjoint from 2b27e044's train, so scoring it on
  2b27e044's val would leak. Auto-discovery picks the newest split dir, which is
  buffer_30/2b27e044 (written 2026-08-25 19:16). This is also the first run where the
  ancestor path actually does anything: commit 9d2d68c stopped the single-token filter
  from discarding every family/genus row before the extension could use it, and gave
  indeterminate "X sp" classes real ancestor ids.
Result: pending
Next: expect the hierarchy sizes line to show more species than 68 (the new split has 73
  classes incl. Delphinidae sp / Larus sp / Sterna sp / Aythya sp / Calonectris sp).
  Then rerun scripts/compare_flat_vs_hcast.py --comet-id 2b27e0442e51469c9cce3fa51927d741.

## 40263761 — 2026-08-26 — submit_USGS_hierarchical.sh — FAILED
Why: retrain H-CAST on the 2b27e044 split (see entry above).
Result: FAILED (exit 1:0) after 3h32m, mid-epoch 7, with NO traceback in either log and
  MaxRSS 15.9G against 60G requested -- not memory, no diagnostic, cause unknown. Training
  itself was healthy: the learning curve tracks 39614374 almost exactly (epoch 6 Species@1
  24.14 here vs 22.95 there), so this is not a regression from the 9d2d68c label changes.
  Two things did confirm: the fixed ancestor path added 121,255 higher-taxon rows, and the
  hierarchy is now species=72 genus=50 family=18 (was 68/49/18) -- the indeterminate classes
  got their own ids as designed.
  Also surfaced a latent problem: at ~28 min/epoch, 100 epochs needs ~47h against the 48h
  wall this script asked for. 39614374 fit in 41h42m only because its train set was smaller.
  DESTRUCTIVE SIDE EFFECT, found 2026-08-26 during /checklog and NOT noticed at the time:
  this run overwrote the wired H-CAST checkpoint. USGS_hierarchical.py saves
  best_checkpoint.pth into --output-dir on every new best from epoch 0, and the submit
  script pointed --output-dir straight at output/usgs_hier, which is the exact path
  boem_conf/hierarchical/hierarchical.yaml serves in production. At 03:50:39 the epoch-5
  weights (Species@1 26.91, 72/50/18) replaced 39614374's (76.72, 68/49/18). No backup
  exists: no other .pth under output/ is newer than 2025-12/2026-03, and the script has no
  Comet logging, so nothing was uploaded. 76.72 is UNRECOVERABLE except by retraining.
  The surviving older checkpoints are not fallbacks -- Dec 2025 usgs_hvit_c2f_b128 measured
  12.81% at the pipeline's geometry, worse than the wreck now in place. Note also that
  output/usgs_hier/species.csv is still the 68-class vocabulary, so the file in production
  now has 72 heads against 68 labels.
Next: see 40272359, then 40306075 which fixes the overwrite.

## 40272359 — 2026-08-26 05:00 — submit_USGS_hierarchical.sh — SUBMITTED
Why: rerun of 40263761. Raised --time 48h -> 96h; the partition allows 14 days and the
  script has no --resume, so a wall-clock kill throws away the entire run. No code change,
  since 40263761's crash left no diagnostic and its learning curve was healthy -- if this
  dies at a similar point that is evidence of something systematic rather than transient.
Result: FAILED (0:53) at 05:00:52 with ZERO elapsed -- killed the same second it started, no
  .out or .err written at all. sacct shows Timelimit=4-00:00:00 accepted and Reason=None, so
  the request was not rejected outright; the batch step was CANCELLED after a node was
  assigned. The ewhite-b QOS MaxWall is exactly 4-00:00:00, so --time=96:00:00 sat precisely
  on the cap. That is the leading explanation but is NOT confirmed: SLURM normally accepts a
  request equal to MaxWall. If a sub-cap run dies the same way, the cause is the node/prolog
  on hpg-b200, not the wall.
Next: superseded by 40306075 (--time 72h, under the cap either way).

## 40306075 — 2026-08-26 14:05 — submit_USGS_hierarchical.sh — COMPLETED
Why: third attempt at the H-CAST retrain on the 2b27e044 split (40263761 crashed at epoch 7,
  40272359 was killed at 0s). Now also the ONLY way back to a working H-CAST at all, since
  40263761 destroyed the 39614374 checkpoint and every surviving fallback is worse than the
  wreck it left behind -- see the 40263761 entry.
  Two changes, both in submit_USGS_hierarchical.sh, no change to the training code:
    1. --time 96:00:00 -> 72:00:00, clear of the ewhite-b QOS 4-day cap that 40272359 sat on.
       Still covers the ~47h that 100 epochs needs at ~28 min/epoch.
    2. --output-dir now output/usgs_hier/run_$SLURM_JOB_ID instead of output/usgs_hier, so a
       crashed run can never again overwrite the checkpoint production reads. Promotion into
       output/usgs_hier/ is now a manual step after a run finishes and its accuracy checks out.
  hierarchical.yaml is deliberately LEFT pointing at the broken checkpoint (user's call,
  2026-08-26) rather than nulled, with a loud warning comment naming this job.
Result: **COMPLETED 2026-08-28T04:06, 1d 14h01m, all 100 epochs, exit 0:0.** Best Species@1
  **77.56** (Species@5 ~94, Genus@1 ~84, Family@1 ~91), reached late (epochs 91-99 all 77.1-77.6).
  Hierarchy sizes species=72 genus=50 family=18, with the synthetic 'Chelonioidea sp'
  (species_id=71) as designed. This BEATS the 76.72 of the 39614374 checkpoint that 40263761
  destroyed, so H-CAST is fully recovered, not merely restored. MaxRSS 15.9G of 60G. No Comet
  (USGS_hierarchical.py still doesn't log). Checkpoint at
  output/usgs_hier/run_40306075/best_checkpoint.pth (run-scoped dir, so it could not overwrite
  production this time).
Next: DONE 2026-08-31 — see the "H-CAST promotion" entry below. Step 4 (compare) is job 40700993.
  Leave expand=30/square=true/eval_crop_ratio=0.875 pinned; that geometry is worth +14 points.

## (no job) — 2026-08-31 — H-CAST promotion: 40306075 wired into production, label-CSV builder fixed
Why: 40306075 finished 2026-08-28 but nothing had been promoted, so production H-CAST
  (boem_conf/hierarchical/hierarchical.yaml) was still serving 40263761's broken epoch-5
  weights (Species@1 26.91, 72 heads against a 68-label CSV). Ran the 4 "Next" steps above.
Changes:
  1. **Checkpoint promoted.** output/usgs_hier/run_40306075/best_checkpoint.pth ->
     output/usgs_hier/best_checkpoint.pth (md5 b4a78942…, verified identical). The broken
     one is preserved as output/usgs_hier/best_checkpoint.broken_40263761_ep5.pth rather than
     deleted. Old 68-class species.csv kept as output/usgs_hier/species.stale68.csv.
     (output/ is gitignored, so none of this is a repo change.)
  2. **scripts/build_hcast_label_csv.py FIXED (uncommitted, tracked).** It could not emit a
     CSV for this checkpoint: the 5 indeterminate "X sp" classes commit 9d2d68c added
     (Aythya/Calonectris/Larus/Sterna sp + Delphinidae sp) get real species ids from
     load_taxonomy_restricted_to_species but are not taxonomy species, so the builder skipped
     them and aborted with "No label for species indices [66,67,68,69,70]". 9d2d68c updated
     USGS_hierarchical.py / taxonomy_hier.py / classification.py but never this script. Added a
     branch: "Larus sp" -> real genus Larus + its family; "Delphinidae sp" -> real family,
     synthetic genus id keyed by the class name so it stays distinct from the real
     "Delphinidae" family row downstream. Turtle path unchanged.
  3. **species.csv regenerated**, off buffer_30/2b27e0442e51469c9cce3fa51927d741's
     usgs_train_split.csv / usgs_val_split.csv (the same split 40306075 trained on). 72 rows,
     genus_index covers 50, family_index covers 18 — matches the checkpoint heads.
  4. **hierarchical.yaml**: BROKEN warning block removed, header comment rewritten to describe
     40306075 (77.56, 72/50/18, promoted 08-31) and keep the 39614374 / 40263761 / Dec-2025
     history as context. checkpoint/label_csv paths unchanged (defaults already correct).
Verified: load_hcast_model(promoted ckpt, new species.csv, expand=30/square=true/crop=0.875)
  loads clean, heads 72/50/18, species_71 = 'Chelonioidea sp', forward on a dummy batch
  returns (B,72)/(B,50)/(B,18). tests/ not run (no H-CAST test module).
Next: commit build_hcast_label_csv.py + hierarchical.yaml (working tree also carries the
  land-filter branch's changes — commit selectively). Job 40700993 (step 4) is done — see below.

## 40700993 — 2026-08-31 — submit_cmp_2b27e044.sh (scratchpad) — SUBMITTED
Why: JOB_LEDGER 40306075 "Next" step 4 — rerun scripts/compare_flat_vs_hcast.py against the
  2b27e044 flat model (matching split) and the promoted 40306075 H-CAST, to decide whether the
  product ensemble still buys ~3 points now that the flat model's cetacean failure is fixed
  (per the 40263760 confusion run, T=4.4613, val acc 0.7815). Uses the existing
  classifier_confusion_2b27e044_* logits on /blue. Scratchpad submit copy so the tracked
  submit_compare_flat_hcast.sh (still targets a3dc30a0) is untouched; output ->
  output/usgs_hier/flat_vs_hcast_val_2b27e044_40306075.csv.
Result: **COMPLETED 2026-08-31T13:47, 38s, exit 0:0.** Sanity check PASSES: H-CAST Species@1
  76.74% on the shared val split (3,964 crops), reproducing the 77.56 the training run logged —
  so the promoted checkpoint, regenerated species.csv and crop geometry are all correct.
  Accuracy (Species@1 / Genus@1 / Family@1): flat CropModel 78.15 / 82.14 / 91.57 (genus/family
  are softmax rollups); H-CAST 76.74 / 80.73 / 90.51 (native heads).
  **Ensembles still earn their keep**: product/log-average 80.34 Species@1, 93.76 Family@1 —
  +2.2 over flat alone (78.14) and +3.2 over H-CAST alone (77.15) on the shared subset. Mean of
  probs 79.76. H-CAST-family × flat-species 79.08.
  Head-to-head: agree on 3,030 crops (90.3% right when they agree); of 934 disagreements flat
  wins 363, H-CAST 307, both wrong 264. 66% of all flat errors sit in the disagree bucket.
  Delphinidae vs Laridae (the motivation): flat alone is now clean — 142/155 cetacean right,
  1→Laridae; ensemble 143/155. The label fixes in 9d2d68c did most of that work; the ensemble
  adds species-rank accuracy on top.
  Output: output/usgs_hier/flat_vs_hcast_val_2b27e044_40306075.csv.
Next: decision for Ben — wire the product ensemble (still ~+3 Species@1) or run H-CAST/flat
  standalone. All four promotion steps are now done and verified; H-CAST is live and correct.

## (no job) — 2026-08-26 — land filter: dialled to zero measured water loss on collaborator request

Collaborators want the land screen maximally gentle: only unambiguous land (houses, trees,
suburban) should be dropped, nothing with water, a lagoon, or a beach that could hold birds.

**Checked Label Studio before touching anything, since the ask referenced "new annotations".**
There aren't any yet: `Bureau of Ocean Energy Management - Land Screen` is still 62/250 tasks
annotated (25 Land / 37 Water, unchanged since 2026-08-24), zero of them Mixed or Unusable, and
`BOEM - Land Screen Validation` (the 400-frame correction pass from the entry above) has only 2/400
done. So today's change is fit on the same 61 frames as the 0.610 operating point, not on new data.

**`scripts/fit_land_filter.py:WATER_LOSS_BUDGET` 0.03 -> 0.0.** Refit operating point: 0.610 ->
**0.920**, land recall 87.5% -> **33.3%**, measured water loss 1/37 -> **0/37**. This is the
"most extreme frames only" end of the curve the fit script already exposes — going further
(t>0.97) zeroes out land recall entirely, i.e. the filter stops doing anything. cv_auc unchanged at
0.968 (only the threshold moved, not the model). Note the zero-loss point is a max() over 37 water
frames, same instability the earlier 0.03 budget was chosen to avoid — one additional hard-negative
water frame could move it again.

**Added a Mixed-frame check to `fit_land_filter.py:main()`**: after fitting, it scores every frame
labelled Mixed and reports how many the chosen threshold would flag as land. Currently prints "none
labelled yet" since there are zero Mixed annotations to check against — this is a report, not a
gate, and becomes the real test of "nothing mixed gets caught" once collaborators produce some.

Tests: `tests/test_land_filter.py` unchanged, 10 passed (uses a synthetic model file, not the
refitted artifact).
Next: (1) once `BOEM - Land Screen Validation` and/or Mixed labels accumulate, rerun
`scripts/fit_land_filter.py` and read the new Mixed-frame line; (2) if Mixed frames still get
flagged at 0.920, the fix is a higher threshold or a Mixed-aware fitting objective, not more Land/
Water data; (3) still nothing in the pipeline calls the land filter.

## (no job) — 2026-08-26 (later same day) — correction: new annotations HAD landed, Mixed check was blind to them

Ben caught this by pointing at a specific task (project 213, task 56032) that had just been
annotated. The "no new annotations" read above was correct when it was made but stale within the
hour: a collaborator was actively labelling while the previous entry was being written. Re-pulling
found (1) one new Water annotation on `Land Screen` (63/250, 25 Land / 38 Water) and (2) both
annotations completed so far on `Land Screen Validation` are **Mixed** -- exactly the class this
whole exercise exists to protect.

**The Mixed-frame check added earlier reported "none labelled yet" even though 2 existed, because
it only looked at `PROJECT_NAME` and only had features for images in `manifest.csv`.** Both real
Mixed frames come from the Validation project's broader mined pool, not the training manifest, so
the merge silently produced zero rows -- not a crash, just a quiet false negative. Fixed in
`scripts/fit_land_filter.py`: the Mixed check now also fetches `VALIDATION_PROJECT_NAME` and falls
back to `new_flight_scores.csv` / `new_flight_scores_deep.csv` for features when a labelled image
isn't in the manifest.

**Refit with the one new Water label: threshold 0.920 -> 0.910, cv_auc 0.968 -> 0.971, land recall
33.3% -> 41.7%, water lost still 0/38.** Checked both real Mixed frames directly against the new
model (matches the script's own printed line):
  C1_L8_F2714_T20260713_112215_915.jpg  p(land)=0.860  flagged=False (model previously called this
    Land at p=0.856 under the OLD 0.610 threshold)
  C4_L3_F4162_T20260712_110808_917.jpg  p(land)=0.907  flagged=False (was Land at p=0.904 under
    0.610)
So the gentler threshold is doing its job on the only two Mixed examples that exist: both would
have been wrongly screened out at 0.610, neither is at 0.910.

Tests: 10 passed, unchanged.
Next: same as above, plus (4) don't trust a "checked Label Studio, nothing new" read as durable --
annotation is ongoing and live; re-pull immediately before reporting counts, not from memory of an
earlier pull in the same session.

## (no job) — 2026-08-26 (later same day) — Label Studio projects retired, and the boundary is uglier than the numbers suggested

Ben asked to back up and delete both Label Studio land projects now that annotation is done with,
then look at actual images around the new 0.910 threshold to judge whether it matches what the
collaborators want.

**Backup before delete:** pulled full raw task JSON (not just image+label) for both projects to
`/blue/ewhite/b.weinstein/BOEM/annotations/land_screen/label_studio_full_backup_20260826.json`
(914 KB) -- `Bureau of Ocean Energy Management - Land Screen` (id 213, 250 tasks, 63 annotated) and
`BOEM - Land Screen Validation` (id 214, 400 tasks, 2 annotated). Verified the annotated counts in
the backup match the live counts before deleting. Both projects deleted via
`label_studio_sdk.Client.delete_project` (204 response, confirmed gone from `get_projects()`).
Nothing in the repo or on /blue depended on the projects existing -- `annotations.csv` and the
scored-frame pools already had everything extracted.

**Added `scripts/viz_land_boundary.py`**: rescoring only needs the four cached features
(struct/fine_edge/chroma/bg_frac) already sitting in `manifest.csv` / `scored_frames.csv` /
`new_flight_scores*.csv` run back through the *current* `land_model.json` -- no need to reopen any
JPEG to get an up-to-date probability. Pulled all four pools (321,963 frames deduped, 20 flights),
rescored with the 0.910 model, and rendered 5 contact sheets (10 frames each, thinned by
`mine_land_examples.round_robin` so no flight/moment dominates) spanning confident-water ->
water-side -> just-below-threshold (kept) -> just-above (cut) -> confident-land (cut). Sent to Ben
as PNGs.

**Two things visible in the images that the threshold number alone did not show:**

1. **The "confident land" tail (p>0.95) is not suburban houses -- it is beach/shoreline, all 4
   frames available in that band (wanted 10, only 4 existed) from a single flight,
   `JPG_20241220_104800`.** Bright sand against a dark waterline, exactly the "beachhead that
   could hold birds" shape collaborators said must stay in, not the houses/trees/suburban target
   this band is supposed to represent. Structurally the model can't tell "sand next to water" from
   "the thing we actually want to cut" -- both produce high struct / low chroma / low bg_frac.
2. **A parking lot with visible cars (`JPG_20260710_155800`, one specific frame) scored p=0.672 --
   comfortably in the "water_side" band, nowhere near the threshold.** That is unambiguous
   suburban development by the collaborators' own definition, and the model is confident it is
   NOT land. This is not a threshold-tuning problem -- moving the operating point cannot fix a
   frame that scores 0.672 when the cut is at 0.910.

**Reading on these two:** the four features (coarse structure, fine edge ratio, colour spread,
background-colour fraction) were built to separate "one material" (water) from "many materials"
(land), and that distinction does not line up with the collaborators' actual criterion (presence of
human development vs. natural water/shoreline/beach). Sand is structurally land-like but is exactly
what should stay in; a parking lot at a certain angle/lighting can look texturally like water. No
threshold choice resolves this -- it is a feature/model limitation, not an operating-point one.

Next: (1) Ben to review the 5 PNGs and confirm whether this is acceptable given nothing currently
in the pipeline calls the land filter (still true), or whether it blocks deployment; (2) if it
blocks deployment, the fix is likely a different feature set or model (e.g. something that can
distinguish built structure from natural texture), not further threshold tuning -- the parking-lot
miss is a hard counterexample to "just raise the threshold"; (3) the flight-level clustering in the
confident-land band (4/4 frames one flight) means that band's "confidence" may just be reporting a
flight-specific sea state/sand type rather than a general land signature -- worth checking whether
that flight is systematically miscalibrated relative to the rest.

## 40994108 — 2026-09-03 — prepare_USGS: fold the completed July review pass into the training corpus

Ben asked for a full refresh now that annotation of the July 2026 surveys is finished:
pull the annotations, retrain detection + flat classification + H-CAST on the new corpus,
and re-measure recall / precision / classification accuracy for the "Refined Model" column
of the survey metrics table
(https://docs.google.com/document/d/11vW9WByJ0qh3brrYqEVHI_5yaMX2_Fx48kEG-LtrFc0).

**Pulled first, live, before anything else** (`scripts/download_annotations.py`), because
annotators work in real time and an earlier pull is never durable. Live project state:
  197 Bureau of Ocean Energy Management - Review        336 tasks, 336 annotated  (100%)
  195 Bureau of Ocean Energy Management - Validation      0 tasks
   65 Bureau of Ocean Energy Management - Training         0 tasks
  217 BOEM - Dolphin Species Review                    2033 tasks, 698 annotated  (34.3%)
Only 197 had anything new. Downloaded 426 boxes over 336 images across all 20 July flights
to `annotations/review/<flight>/20260903_120646.csv`: **374 real / 52 FalsePositive**.
All 336 images resolve under `BOEM/imagery/<flight>/` — nothing missing.

Project 217 (the dolphin one-off) is deliberately NOT in this refresh. It is a separate
species-review of existing boxes, it is only a third done, and it is not one of the three
instances in `boem_conf/annotation/label_studio.yaml`, so nothing reads it.

Backup: 20 new files, **0 changed** (`scripts/backup_annotations.py`), committed on branch
`retrain-july-2026`. A "changed" here would have meant an overwritten annotation; there were none.

This job: `sbatch submit_prepare_annotations.sh`, 32 CPUs, no GPU. Regenerates detection
crops for the 336 images whose annotation CSVs are now newer, copies them into
`training/crops`, and rewrites train/test/zero_shot. Zero-shot flights held at
JPG_20260202_141900 + JPG_20260201_134000 (unchanged from the initial-model run) so the
refined numbers land on the same held-out flights and stay comparable.

Note on where the new data lands: `create_train_test_split` groups `annotations/review`
with `annotations/train`, so the July review boxes become TRAINING data. The refined
metrics are still measured on the same held-out test + zero-shot split, not on these.

Next: on completion, (1) `submit_USGS_classification.sh` (flat, writes the split dir),
(2) `submit_USGS_detection_combined.sh` (detection, independent), then (3)
`submit_USGS_hierarchical.sh` off the flat run's split for direct comparability.
GPU QOS is currently saturated by MillionTrees jobs, so the GPU stages will queue.

### 40994108 result — COMPLETED, 45m25s

Corpus after the refresh: **train 656,990 rows / test 133,272 / zero_shot 22,996** (942 object
images + 21,738 empty). All 20 July flights recropped (368 images; the extra 32 over the 336
just-annotated are images carried from earlier pulls whose CSVs were also touched).

Verified the new labels actually reached the classification corpus rather than only the
detection side: all 336 review images have a per-image CSV under `training/crops`, carrying
**419 real boxes** (374 annotation boxes, +45 from boxes straddling a patch boundary — normal
`split_raster` duplication) — Thalasseus maximus 156, Sterninae 71, Phalacrocorax auritus 53,
Tursiops truncatus 17, Chelonioidea sp 5, and so on. The 52 FalsePositive boxes do not appear
as positives; they go to the hard-negative bucket, which is where they are useful.

### Where the Google Doc's "Initial Model" numbers actually come from

Established before retraining, so the Refined column is measured the same way rather than by
a different definition that happens to look better. `reports/summer_2026_aerial_survey.html`
names each metric and `scripts/threshold_sweep.py --report
/blue/ewhite/b.weinstein/BOEM/threshold_sweep_a09c6933_e16.json` reproduces the detection row
exactly at threshold 0.700:

  Detection Recall     75.8%  = **image** recall (share of frames holding an animal that surface)
  Detection Precision  90.2%  = box precision
  (box recall — "individuals" — is 44.3% at the same point, and is NOT the doc's recall row)
  Empty Frame Accuracy 99.9%  = detection training log
  Species/Genus/Family 76.7 / 82.2 / 89.1 = H-CAST job 39614374 val log
  Number of Species    68     = H-CAST species head count (the report's "70" is the flat
                                CropModel's class count — different model, don't mix them)

**The doc's two blank rows already have initial-model answers**, from
`scripts/survey_metrics.py a3dc30a085f5442393736ecd96b564c5` against the pre-July
`output/corpus_abundance.csv` (preserved as `corpus_abundance.pre_july.csv` before the refresh
invalidated it):
  Rank 10 Abundance : **79.9%** (10 species = 76.1% of individuals)
  90% Abundance     : **79.5%** (22 species = 90.5% of individuals)
  long tail: the other 46 species are 9.5% of individuals at 49.9% macro accuracy.

Also measured the same way for 2b27e044 (the flat CropModel trained 2026-08-26 and paired to
H-CAST 40306075, but never promoted into boem_config — that still points at a3dc30a0):
overall val 0.7815 vs 0.7564, rank-10 81.2%, 90% abundance 80.7%.

Next: GPU stages are queued behind `QOSGrpGRES` (MillionTrees is holding the group GPU limit).

## 41098248 — 2026-09-04 — submit_USGS_classification_balance_factor2.sh — SUBMITTED
Why: Bracket the class-balance downsampling cap (`gentle_class_balance` in
scripts/USGS_classification.py) around the 40994173 baseline. That factor was
hardcoded (4.0) and unlogged; made it a CLI-overridable hydra param
(`classification_model.class_balance_factor`, default 4.0, `null` disables
downsampling) so this run and 41098249 aren't one-off patches.
This run: `class_balance_factor=2.0` (tighter cap, closer to full per-class
balance — expect a smaller train pool than 40994173's 59,492 and likely
higher macro precision / lower micro accuracy).
Result: pending.
Next: compare micro accuracy, macro precision, and per-class zeros against
40994173 (factor=4.0, micro 0.7651/macro 0.6530) and 41098249 (no cap).

## 41098249 — 2026-09-04 — submit_USGS_classification_balance_none.sh — SUBMITTED
Why: Other end of the same bracket — `class_balance_factor=null`, i.e. no
downsampling at all (full ~176,847-row train pool, natural class imbalance).
Same code/config change as 41098248. Expect longer wall clock than the
4x-cap run (pool is ~3x larger) and likely higher micro accuracy but worse
performance on rare classes (majority-class dominance unchecked).
Result: pending.
Next: same comparison as above; if none of the three arms clearly wins on
both micro and macro, that's itself the answer — the cap factor isn't the
lever to pull and effort should go elsewhere (e.g. more data for the
zero-recall classes listed in 40994173's entry).

## 41840299 — 2026-09-12 11:43 — submit_window_sweep.sh — SUBMITTED
Why: The Year-2 annual report needs detection recall / precision / empty-frame rate at BOTH
ends of the window (2025-09-16 .. 2026-09-15) and **no such measurement exists**. Checked
Comet directly: 1,233 BOEM experiments ran in the window, only 82 log any eval metric, and
the earliest logging box_precision / box_recall / empty_frame_accuracy is 2026-05-27
(0b6c36df). Everything from 2025-09 to 2026-05 logged training losses only
(val_classification / val_bbox_regression). This is a measurement gap, not a data gap — the
weights survive, so it is fixable retroactively.

Two checkpoints, one job, same pinned holdout (648 reviewed frames / 1,229 animals,
JPG_20260201_134000 + JPG_20260202_141900), same script and settings as 39385379 so the
curves are directly comparable to the existing a09c6933 / 55d29b2c JSONs:
  START  detection/checkpoints/JPG_20241219_165600/ee7ba70a6bdf47ae99eab2b8f3024bce.ckpt
         trained 2025-09-18, Comet ee7ba70a, val_classification 0.0523. Best of the 52
         detection checkpoints written 2025-09-16..10-15.
  END    training/checkpoints/1968e962113f4c57bc6bf5f07fae1b25/epoch29-val_cls0.0899.ckpt
         job 40994172, 2026-09-03, best of 30 epochs.

**Both holdouts are clean by construction, which is the point of these two picks:**
ee7ba70a predates the Feb-2026 holdout flights entirely (they did not exist when it trained);
1968e962 was trained after the 2026-08-06 pinning that explicitly excludes them.

CAVEAT ON THE START CHECKPOINT: this is a *contemporaneous* pipeline-trained model, NOT the
one boem_config.yaml actually pointed at on 2025-09-30. That was
`UBFAI Images with Detection Data/checkpoints/f3c687c8824f4b9fafa4bafbbe3fad8b.pl`, which
**no longer exists on /blue**. So the start row characterises "a detector of that vintage",
not "the deployed detector", and the report must say so.

**a09c6933/epoch16 is deliberately NOT re-run** — threshold_sweep_a09c6933_e16.json
(2026-08-13) already holds it. It is the contamination control: it was trained 2026-07-07,
a month BEFORE the holdout was pinned, when prepare drew holdout flights at random, and its
July split was overwritten by later prepare runs so it cannot be recovered. The ledger vouches
that the two flights were excluded for 38834235/55d29b2c (see the 39385379 entry) but says
nothing equivalent for a09c6933. **This matters beyond this job: the 75.8% frame recall /
90.2% precision currently in reports/summer_2026_aerial_survey.html and the survey metrics
Google Doc come from a09c6933 and may be measured partly on flights it trained on.** If the
two clean checkpoints bracket it sensibly and a09c6933 sits anomalously high, that is the
signal. It is not proof either way, but it is the only test available without the lost split.

Result: pending.
Next: read all four JSONs with `scripts/threshold_sweep.py --report`; fill the start/end row
of the annual report (reports/annual_report_year2_highlights.md) and the still-blank "Refined
Model" column of the survey metrics doc from the END sweep.

### 41840299 interim — sweep 1 of 2 FAILED, sweep 2 running; and the deployed start-of-window
### checkpoint is confirmed LOST (but its metrics survive in Comet)

**Sweep 2 (END, 1968e962/epoch29) is running normally.** Sweep 1 (START, ee7ba70a) died
instantly: `_pickle.UnpicklingError` — the 2025-vintage checkpoint pickles its
hyper_parameters as an omegaconf DictConfig, and torch's default `weights_only=True` refuses
it. Newer checkpoints are unaffected.

**Behind that was a second, real problem: library drift.** Forcing weights_only=False gets
past the unpickle and then hits `ConfigAttributeError: Missing key detections_per_img`. The
2025 config is structurally older than what the installed deepforest expects — it carries a
nested `retinanet: {score_thresh: 0.3}` block and lacks SEVEN keys the current default config
has: detections_per_img, topk_candidates, precision, matmul_precision, log_root, cropmodel,
point. Same class of failure as 33084407 (stale checkpoint vs installed deepforest).
Resolved by injecting the current library defaults, verified loading clean
(label_dict {'Object': 0}, detections_per_img 300, topk_candidates 1000 — the last two are
torchvision RetinaNet defaults, so they almost certainly match what the 2025 model actually
ran with rather than being invented). Patched copy written to the session scratchpad; the
original on /blue is untouched. Wrapper + submit kept OUT of the tracked tree (scratchpad),
per the 40700993 precedent — this is a one-off report measurement, not a production path.

**The checkpoint boem_config.yaml actually pointed at on 2025-09-30 no longer exists.**
`UBFAI Images with Detection Data/checkpoints/f3c687c8824f4b9fafa4bafbbe3fad8b.pl` — a
filesystem-wide search of /blue/ewhite/b.weinstein and /orange/ewhite/b.weinstein returns
nothing, and the entire `UBFAI Images with Detection Data` directory is gone (only
`UBFAI Data Collection` remains). The oldest surviving final `.pl` is 9a203c4f (2025-06-13).

**But Comet preserved that lost model's identity and metrics**, which partly answers the
report question from the record alone:
  f3c687c8 "famous_honeyberry_6397" — **trained 2025-06-11**, i.e. the detector deployed at
  the start of Year 2 was already three months old when the window opened.
  box_precision 0.8135 · box_recall 0.1578 · val_classification 0.1269
  (DeepForest training-set eval on that run's own split, with the ceilinged box_recall — NOT
  comparable to the holdout sweep, but it fixes the vintage.)
  9a203c4f (2025-06-13) is a degenerate run — box_precision 0.0020 — and is not a usable
  substitute.

**Consequence for the report, to state rather than paper over:** the START row will describe
ee7ba70a, a per-flight pipeline fine-tune from 2025-09-18, whereas the END row describes a
corpus-wide retrain. Those are different KINDS of artifact, not just different vintages, and
the deployed-at-the-time model cannot be measured because its weights are gone.

Next: 41840299 sweep 2 gives the END row; the scratchpad retry gives the START row.

### Metric taxonomy — "zero-shot" and "validation" box recall are two different numbers, and today's 44.3% / 75.8% are BOTH zero-shot

Ben's correction, 2026-09-12: a gallery of "missed individuals" was built off
`threshold_sweep_a09c6933_e16.json` and presented alongside a claim that 44.3% box recall was
low. Both **44.3% box recall** and **75.8% recall** (the number already in
`reports/summer_2026_aerial_survey.html`) come from that SAME sweep, on the SAME two pinned
zero-shot holdout flights (JPG_20260202_141900, JPG_20260201_134000). They differ only in
unit — 44.3% is box-level (individuals matched by IoU 0.4 at score>=0.70), 75.8% is
frame-level (share of frames with ground truth that surfaced any detection). **Neither is a
validation number**, and the 75.8% is not "secretly the validation figure" — that was a
reasonable guess but wrong.

What "validation box recall" should mean: the same clean IoU-matching method
(`deepforest.evaluate.evaluate_boxes`, no empty-frame denominator — i.e. the same approach
`threshold_sweep.py` already uses), applied instead to held-out images from flights that WERE
in the detector's training corpus (in-distribution). This is the number Ben actually wants
tracked going forward — "in no situation are we going to ask [the detector] to do this
zero-shot," and zero-shot recall always carries some baked-in annotator-vs-detector gap no
matter how good the model gets.

**We do not currently have a trustworthy validation box recall for a09c6933** (the production
checkpoint). Checked two candidates, both unusable:
  1. `annotations/validation/` (189 flight folders, the in-distribution tier
     `src/pipeline.py`'s `PipelineEvaluation.evaluate_detection()` is built to consume) is the
     right INPUT, but nothing in Comet shows that clean evaluation was ever run and logged for
     a09c6933's training job specifically.
  2. Comet experiment `a09c69331af8496380cbf99e3859d656` ("detection_posfrac0.5") does log its
     own `box_recall` (0.799 current), `box_precision` (0.928), `empty_frame_accuracy` (0.998)
     — but that's DeepForest's built-in training-time `RecallPrecision` callback, the metric
     `deepforest_box_recall_issue.md` documents as ceilinged by empty-frame count and already
     flagged three times elsewhere in this ledger as **not comparable across runs**. It also
     ran on that job's own internal "posfrac0.5" resample, not the `annotations/validation/`
     tier. It is a third, differently-biased number — do not relabel it as "the validation
     recall." (A fourth number, `zero_shot_pretraining_box_recall` = 0.459 on the same
     experiment at step 0, is yet another quantity — logged before this run's fine-tuning
     started, close to but not equal to 44.3%. Not investigated further; noted so it isn't
     mistaken for either real number.)
  3. a09c6933's exact train/val split is unrecoverable (see the 41840299 entry above), so a
     clean validation number can't even be reconstructed retroactively for this checkpoint.

**Standard going forward: every detection checkpoint gets two numbers, both via the clean
IoU-matching method, both against a split that is pinned to disk and never overwritten:**
  - **validation box recall** — held out from that run's own training flights (in-distribution)
  - **zero-shot box recall** — the permanent pinned holdout flights (out-of-distribution)
Always label which is which; never report one number called just "recall."

### 41840299 + 41840640 result — BOTH COMPLETED (15m25s / 14m07s), exit 0:0

Four checkpoints now measured on the identical pinned holdout (648 reviewed frames, 1,229
objects, 2,000-frame queue sample, IoU 0.4). JSONs in /blue/ewhite/b.weinstein/BOEM/
threshold_sweep_{window_start_ee7ba70a,window_end_1968e962_e29,a09c6933_e16,55d29b2c_e08}.json.

**RECALL CEILING ROSE MONOTONICALLY ACROSS YEAR 2 — the cleanest single result:**
  START ee7ba70a (2025-09-18)  64.2%   score range 0.010-0.997
  MID   a09c6933 (2026-07-07)  67.8%   score range 0.010-0.931
  END   1968e962 (2026-09-03)  71.4%   score range 0.010-0.993
This is the metric min_score cannot touch (a third of objects were invisible at ANY
threshold), so +7.2 points of ceiling is real detector improvement, not calibration.

**At MATCHED PRECISION ~85% (the fairest cross-model point, since score distributions differ):**
                              thr  boxRec   prec  imgRec  queue img/1k
  START ee7ba70a             0.70   51.5%  85.4%   87.5%          2.0
  MID   a09c6933             0.50   57.9%  84.4%   94.1%          1.0
  END   1968e962             0.60   61.0%  84.7%   98.2%          1.0
  -> +9.5 pts box recall, +10.7 pts image recall across the window at equal precision.

**At MATCHED IMAGE RECALL >=97%, the annotator cost collapsed 40x:**
  START 0.35 -> 97.6% img recall for 40.0 queue img/1k
  END   0.60 -> 98.2% img recall for  1.0 queue img/1k
  Better recall for a fortieth of the review burden.

**Empty-water pass rate at 0.70, measured on unscreened survey frames (not a training log):**
  START 99.80% · MID 99.90% · END 99.90% (1-2 of every 1,000 frames flagged).

**THE CONTAMINATION HYPOTHESIS IS NOT SUPPORTED — and the reason is the opposite of what was
feared.** a09c6933 does not sit anomalously HIGH between the two clean checkpoints; at the
adopted 0.70 cut it is the WORST of the three (44.3% box recall / 75.8% image recall, vs
51.5%/87.5% for a 2025 model and 57.9%/94.2% for the Sept 2026 one). A checkpoint that had
memorised these flights could not underperform a model that has never seen them. So the
75.8% / 90.2% in reports/summer_2026_aerial_survey.html and the survey metrics doc is NOT
inflated by leakage. The undocumented July split remains undocumented, but it no longer
threatens the reported numbers.

**What it IS, is score compression.** a09c6933 never exceeds 0.931 on this holdout while both
other checkpoints reach ~0.995, so a fixed 0.70 cut bites far deeper into its distribution.
That is why it looks bad at 0.70 and fine at 0.50 — a calibration artifact of that
checkpoint, which is exactly the portability trap the 39385379 entry documented.

**ACTIONABLE: boem_config.yaml still points at a09c6933, and 1968e962 beats it decisively at
the SAME 0.70 threshold — image recall 94.2% vs 75.8% (+18.4 points), box recall 57.9% vs
44.3%, precision 86.6% vs 90.2% (-3.6).** Promoting it would recover roughly a fifth of all
occupied frames currently being passed over, at a small precision cost. Not done here: a
promotion invalidates every prediction cache (see the 08-12 entry) and is Ben's call.

**"Refined Model" column of the survey metrics doc can now be filled** from END at 0.70:
detection recall (frames) 94.2%, detection recall (individuals) 57.9%, detection precision
86.6%, empty-frame 99.9%.

CAVEAT to carry into the report: START is a per-flight pipeline fine-tune, END a corpus-wide
retrain — different KINDS of artifact. The genuinely deployed 2025-09 model (f3c687c8,
trained 2025-06-11) cannot be measured; its weights are gone.
Next: Ben to decide on promoting 1968e962; update reports/annual_report_year2_highlights.md
(done) and the Google Doc's Refined column.

## (no job) — 2026-09-13 — detection promotion: 1968e962/epoch29 wired into production

Ben's call, acting on the 41840299/41840640 result. `boem_conf/boem_config.yaml`
detection_model.checkpoint: a09c6933/epoch16 -> 1968e962/epoch29 (job 40994172).
Committed 1e09fe5 on branch `retrain-july-2026`.

Justification (ZERO-SHOT, pinned Feb holdout — NOT validation): at the same 0.70 cut,
image recall 94.2% vs 75.8%, box recall 57.9% vs 44.3%, precision 86.6% vs 90.2%; box-recall
ceiling 71.4% vs 67.8%. Recorded next to the checkpoint path, per the pairing rule.

**Verified rather than assumed — cache safety.** The worry was that promoting a checkpoint
while leaving predict.min_score unchanged would leave every `.prediction_cache` looking valid
and silently serve a09c6933 boxes. It does not: `src/pipeline.py:505` gates reuse on
`cached_ckpt == actual_detection_checkpoint` AND min_score, so the swap forces a full
re-predict of any flight. Cost is a re-run, not a correctness risk.

**Verified — the live floor.** 1968e962 carries the same baked-in `score_thresh: 0.4` as the
a09c6933 family, and `detection.load()` pushes predict.min_score into it, so the live model
reports score_thresh 0.70. Config resolves with all three gates (predict.min_score,
human_review.min_detection_score, active_learning.min_detection_score) at 0.70 and
label_dict {'Object': 0}.

**LEFT OPEN AND FLAGGED IN THE CONFIG: 0.70 is not re-derived for this checkpoint.** It was
fitted to a09c6933 on JULY SURVEY imagery (the Feb-derived 0.30 famously did not transfer),
whereas the promotion evidence is the Feb holdout. 1968e962 scores higher overall (holdout max
0.993 vs 0.931), so it may push foam above 0.70 that a09c6933 kept below — and excluding foam
is the whole purpose of this gate. Holding 0.70 cannot lose frames relative to the model being
replaced, so the promotion is safe in the recall direction; the risk is precision on survey
imagery. Job 41939457 (below) measures it. **Until that lands, treat survey species counts
from this pairing as unverified.**

**PRE-EXISTING BREAK, unrelated to this change but worth knowing:** `tests/` is 86 passed /
1 failed / 1 skipped, and the failure is
`tests/test_detection.py::test_detection_preprocess_and_train` ->
`TypeError: deepforest.__init__() got an unexpected keyword argument 'label_dict'` at
`src/detection.py:275`. Confirmed pre-existing by stashing the config change and re-running.
It is in the from-scratch branch of `preprocess_and_train` (no checkpoint), NOT the
`load(checkpoint)` path production uses — so it does not affect this promotion, but **the
next detection retrain from scratch will fail** until `main.deepforest(label_dict=...)` is
updated for the installed deepforest. Same class of drift as the 2025-checkpoint config gap.

## 41939457 — 2026-09-13 — submit_july_floor_check.sh — SUBMITTED
Why: close the open risk above. Measures 1968e962/epoch29's score distribution on JULY survey
imagery — the substrate 0.70 was actually derived on — using threshold_sweep.py's QUEUE half
(boxes and images per 1,000 unscreened frames at each threshold). Two flights chosen because
they carried 25,280 of the 41,694 boxes in the 0.40-era survey and are the known foam-heavy
pair (small ~20-25px detections on bright specks in chop).
The RECALL half of the output is meaningless here — these flights have no fully-reviewed
ground truth, only the pinned Feb pair does — and must be ignored; recall is already answered
by 41840299/41840640. Script lives in /blue/ewhite/b.weinstein/BOEM/report_sweeps/ rather than
the tracked tree (one-off verification, and /tmp is node-local so it cannot go in a scratchpad).
Result: pending.
Next: compare boxes/1k at 0.70 against what a09c6933 produced on the same flights (388 boxes
across 533,876 frames survey-wide). A large excess is the foam signal and means min_score must
be re-derived upward for this checkpoint before any survey run; a comparable number means 0.70
transfers and the pairing can be marked verified in boem_config.yaml.

### 41939457 result — COMPLETED 26m56s, exit 0:0 — THE FOAM RISK DID NOT MATERIALISE

1968e962/epoch29 on the two foam-heavy July flights (JPG_20260712_100400 +
JPG_20260712_113200), 3,000-frame queue sample, score range 0.0100-0.9903 over 149,995 raw
boxes:
    thresh   images/1k   boxes/1k
      0.40      99.3       126.3
      0.50      31.7        36.3
      0.60       6.3         6.3
      0.70       0.67        0.67
      0.85       0.33        0.33

**It emits FEWER boxes than a09c6933, not more — the opposite of the stated risk.** Measured
a09c6933 on the SAME two flights off their 0.70 caches: 120 boxes over 119 images in 57,657
frames = **2.08 boxes/1k vs the new model's 0.67**, about a third as many. The gap is wider
lower down: at 0.40 the new model gives 126 boxes/1k where the 0.40-era run gave 25,280 boxes
over those same 57,657 frames = **438/1k, ~3.5x more**.

**Reading: this is a model that learned to reject foam while scoring real animals higher.**
Its training corpus (job 40994108) is the first to carry the July review pass's 52
human-marked FalsePositives as hard negatives, which is exactly the foam. Simultaneously
higher zero-shot recall on reviewed frames (94.2% vs 75.8% image recall) and ~3x fewer
detections on unreviewed foam-heavy survey frames is the signature you would want.

**DO NOT OVER-READ — 0.67 boxes/1k on 3,000 frames is TWO boxes.** That is the sample's
resolution floor, the same limit flagged in the 39385379 entry. It supports "no foam excess"
and nothing finer. It CANNOT settle the opposite question — whether the new model is now too
conservative on July imagery and dropping real animals. The Feb zero-shot holdout says recall
improved, but Feb and July differ sharply (79.1% of Feb boxes above 0.85 vs 1.4% of July), so
that does not simply transfer. **A July-imagery recall answer requires reviewed July ground
truth, which does not exist outside the pinned Feb pair** — the LS 197 review pass labelled
detections, not every animal in each frame, so it cannot measure what was missed.

Config updated: predict.min_score 0.70 pairing marked VERIFIED for 1968e962/epoch29, with the
numbers and the two-box caveat inline. Survey species counts from this pairing are no longer
blocked on this check, though they remain machine output pending species-level review.
Next: (1) the per-class share clearing the cut, and the Morus crop eyeball, still need a survey
run on the new checkpoint to produce; (2) if July recall ever needs answering, it needs a
fully-reviewed July frame set, which is a new annotation ask, not a measurement.

## 44961750-44961790 (20 jobs) — 2026-10-06 — submit_all_flights.sh --b200 --time 06:00:00 — SUBMITTED
Why: Ben asked for the July survey rerun so annotations, predictions and reports are all current.
Annotations first: `scripts/download_annotations.py` (train/validation: none new; review: the same 426
boxes / 336 images / 20 flights re-pulled, tasks are left on the server by this script). Backup sync:
0 changed, 20 new timestamped files, committed c12ad88. check_annotations=False in the fan-out.
**This is NOT cache-only.** All 20 July caches carry detection_checkpoint.txt = a09c6933/epoch16, but
production is now 1968e962/epoch29, so the cache is invalid and every flight re-detects ALL its frames:
533,876 images total (largest 61,900), ~36 GPU-h on B200 per the benchmark in submit_all_flights.sh.
Config: 1968e962/epoch29, predict.min_score 0.70, extra overrides = the documented n=0 gates +
flythrough off (no Label Studio upload). Rewrites each flight's `.prediction_cache` and reports.
Known: JPG_20260711_131000 has no capture CSV, expect 19/20 reports.
Result: all 20 COMPLETED exit 0 (23m-4h35m each, none cache-reused, as expected), BUT 17/20 reports regenerated:
 - **JPG_20260710_155800 (44961750) and JPG_20260712_125900 (44961775) CRASHED** with `KeyError: 'label'` at
   src/pipeline_evaluation.py:126 (`_evaluate_hierarchical_metrics`), in `pipeline_monitor.evaluate()` BEFORE the
   report step. SLURM still says exit 0 because the batch script continues (throughput.csv rc=1). Their
   predictions were rewritten but their reports under imagery/reports/ are STALE (08-20). Likely cause: every
   annotation on these flights is filtered out before the 2-word-label filter, leaving an empty frame that
   `ann[ann["label"].apply(...)]` then column-selects to no columns. Needs an early `if ann.empty` return.
 - JPG_20260711_131000 produced no report (no capture CSV), as predicted.
 - Frigatebirds: Fregata magnificens now in observations_table.csv: 083900=4, 092800=2, 100400=3, 101500=4 (13/13).
Pool sizes at 0.70 on 1968e962: 3-77 boxes per flight, 459 boxes total.
Next: confirm 20/20 completed with `^Pool: [0-9]+ images with` in logs (not `>=0.7 detections`), check
reports/<flight>/taxonomic_summary.csv, then compare boxes/1k against the 0.67/1k floor-check figure.

## 45711962 (JPG_20260710_155800), 45711965 (JPG_20260712_125900) — 2026-10-12 — submit_all_flights.sh --b200 --time 01:00:00 — SUBMITTED
Why: the two flights whose reports were stale after 44961750-44961790 (evaluation crashed `KeyError: 'label'`).
Root cause reproduced in pandas: in `_evaluate_hierarchical_metrics` (src/pipeline_evaluation.py), when the
label filters leave `ann` empty, `ann["label"].apply(...)` returns an empty object Series, and `ann[<that>]` is
treated as a column selection, dropping every column, so the next `ann["label"]` raises. Fix: return early on
empty `ann` before the `.apply` lines (uncommitted at submit time).
Config: cache-only recipe (caches already 1968e962/epoch29 @ 0.70, so no re-detection) with check_annotations=False,
n=0 gates, flythrough off.
Result: both COMPLETED exit 0 (2m40s, 2m58s); reports regenerated 2026-10-12, KeyError fix confirmed. 19/20 flights now have
current reports (131000 has no capture CSV).
Follow-up: sample_crops/ was never cleared, so Aug 20 crops lingered under outdated labels (e.g. Tursiops_truncatus_000.png was
the human-verified Fregata box on C5_L1_F311). select_sample_crops now rmtree's the folder; 77 stale PNGs deleted across the 19 flights.
Zip: /blue/ewhite/b.weinstein/BOEM/July2026_flight_reports_20261012_v2.zip (19 flights, no fullsize_example.png).
(old Next, done:) confirm reports under imagery/reports/<flight>/ are dated today, then build the zip with all 19 flights
(131000 has no capture CSV, no report).

## 45773425 (1968e962/epoch29), 45773426 (a09c6933/epoch16) — 2026-10-13 — report_sweeps/submit_paired_compare.sh — SUBMITTED
Why: Ben asked whether the new detector "ranks everything higher" vs the old one and whether to go back to a09c6933.
Prior evidence is Feb-holdout and 2 foam flights only; there is no PAIRED raw-score comparison on July frames, and the
cache comparison is confounded (reviewed frames are excluded from the new pool, and the 82 loon/scoter/eider boxes were
selected on new>=0.70, which biases any "old scored lower" reading). Both checkpoints are run on the IDENTICAL frame set
at floor 0.01 with all raw boxes saved: (labelled) every July frame with human annotations, GT = those boxes;
(random) seeded 2,000 unscreened July frames; (group) the frames carrying a current Gavia/Melanitta/Somateria box.
Script + submit file: /blue/ewhite/b.weinstein/BOEM/report_sweeps/{paired_detector_compare.py,submit_paired_compare.sh}
(not in the repo, one-off). Outputs: /blue/ewhite/b.weinstein/BOEM/paired_{new_1968e962,old_a09c6933}/.
Caveat built in: July GT is the REVIEW pass (queued boxes only, picked by a09c6933 >=0.70) so recall there is "found what
the old detector found and a human confirmed", biased toward the old model; it cannot show new-model extra recall.
Result: both COMPLETED exit 0 (17m34s / 17m10s). Frames: 389 labelled, 2,000 random, 80 group (2 of the 82 share a frame).
 - NOT a uniform upward shift. Matched box pairs (n=2,077, Spearman 0.63): old 0.45->new 0.43, 0.54->0.52, 0.64->0.64; they
   diverge only at the top (old 0.80->new 0.87). Old is COMPRESSED: raw max on the 2,000 random frames 0.646 vs new 0.898.
 - Random unscreened frames, boxes/1k at 0.5/0.6/0.7: new 16.5/4.0/1.0, old 7.0/1.0/0.0. At 0.70 that is 2 vs 0 boxes: no resolution.
 - July labelled frames at 0.70: confirmed animals found old 315/468 vs new 312/468 (305 shared); human-FalsePositive foam still
   firing old 54/175 vs new 9/175; at >=0.80 confirmed animals old 188 vs new 300. CONTAMINATED FOR NEW: 1968e962 trained on the July
   review pass (animals + 52 FalsePositives), a09c6933 did not, so this favours new and is NOT clean evidence; the Feb holdout
   (94.2% vs 75.8% image recall at 0.70) and the random-frame pairing are the clean tests. 67% ceiling for both = box-edit/IoU matching.
 - Top boxes on random frames for BOTH models are dominated by chromatically-fringed glint pairs (the Fratercula/eider artifact);
   new's top box (0.90) is a sea turtle. Going back to a09c6933 would not remove these.
Outputs: /blue/ewhite/b.weinstein/BOEM/paired_{new_1968e962,old_a09c6933}/*_boxes.csv.
Next (done): paired box matching (IoU>0.3) -> score shift per matched box, box counts per threshold, recall on confirmed July
animals, and eyeball the new-only / old-only boxes in the loon/scoter/eider group.

## 45790634 — 2026-10-13 — submit_regenerate_reports.sh '*JPG_202607*' — SUBMITTED
Why: Ben asked to regenerate the July reports through the new report-only path (branch
review-holdout-on-detector-change, 93e4035) instead of re-running detection. Goal: reports that carry the
current Label Studio labels, hold unreviewed uncertain frames out (detector changed a09c6933 -> 1968e962 after
the Aug 22 review queue), and ship report_provenance.json + a human/model `source` column.
Annotations first: scripts/download_annotations.py re-pulled review = 426 boxes / 336 images / 20 flights
(train/validation: none); backup sync 20 new, 0 changed.
Config: ONE CPU job (4 cpu, 32 GB, 4 h), serial over the 20 flights, main.py report_only=True
check_annotations=False flythrough_video.enabled=False. No model loaded, no Label Studio upload, caches untouched.
OVERWRITES /blue/ewhite/b.weinstein/BOEM/imagery/reports/<flight>/ (the 2026-10-12 reports in
July2026_flight_reports_20261012_v2.zip are preserved in that zip).
Expect: 19 reports (131000 has no capture CSV); human rows unchanged; model rows on held frames removed
(dry run on JPG_20260712_100400: 187 -> 145 rows, 42 model rows on 41 frames held).
Next: check log for FAILED lines, compare row counts per flight against the v2 zip, then decide on a v3 zip.
Result (45790634): COMPLETED 33m07s, exit 0:0, no FAILED lines. 19/19 reports regenerated 2026-10-13 (131000: no capture
CSV, as expected). Checked against July2026_flight_reports_20261012_v2.zip, per flight: human rows identical in all 19;
model rows identical apart from held frames in all 19. Totals 994 -> 606 rows = 475 human + 131 model; 388 model rows
on held frames removed (top: Chelonioidea sp 56, Tursiops truncatus 43, Larus delawarensis 32, Somateria mollissima 30,
Clangula hyemalis 28). 382 frames held across the 20 flights. Loon/scoter/eider now: Gavia 6 (5 human), Melanitta 4
(1 human), Somateria 68 (48 human) -- 24 model rows remain because classifier and H-CAST agree confidently.
Known noise: two "Error processing image" crop lines for the label "Larus delawarensis/argentatus" (slash in filename);
same error is in the 2026-10-06 logs, not new.
Next: the 382 held frames are NOT in Label Studio -- report_only never uploads. Queue them (full pipeline upload or a
one-off upload from the caches) before the held rows can return; no v3 zip built yet.

## 45924470-45924495 — 2026-10-14 — regenerate EVERY reportable flight after the FalsePositive-label fix — SUBMITTED
Why: Ben found a FalsePositive crop (JPG_20260712_113200 C3_L1_F118, "Chroicocephalus philadelphia") shipped as a
human-verified row. Root cause: a box rejected in Label Studio keeps the model's prefilled species in the per-region
taxonomy; convert_json_to_dataframe emitted both rows, the pipeline dropped the FalsePositive one and kept the species.
1,027 boxes / 220 frames / 65 flights in the newest downloads; July: 103 boxes / 10 frames, incl. all 48 human eiders.
prepare_USGS read the same CSVs, so these were training positives too. Fixed in 18f5ab3 (parser by region id;
read_label_studio_csvs for existing CSVs, shared by gather_data and prepare_USGS). Ben: "regenerate all reports for
any flight we have, this is serious."
Annotations first: download_annotations.py -> review 425 rows / 336 images / 20 flights (426 yesterday: the 1-row drop
is the fix collapsing a FalsePositive+Sterninae box on JPG_20260711_131000 C7_L2_F1307, not an edit). Backup 20 new, 0 changed.
Scope: 32 flights with imagery; 27 have a capture CSV (the 5 without -- 20241219_120500/131500/150200,
20260202_141900, 20260711_131000 -- cannot produce a report).
 (a) 19 July flights: caches are 1968e962 + a3dc30a0 -> report-only, one CPU job.
 (b) 8 older flights (20241219_160100, _164400, 20241220_104800, _145900, 20260201_093500, _134000, 20260202_094800,
     _122400; 320,081 images): caches are detector a1c56496 with no classifier stamp, so report-only refuses ->
     full pipeline on B200, one job each, --time 12:00:00. Overrides: human_review.n=0 active_learning.n_images=0
     active_testing.n_images=0 flythrough_video.enabled=False (no Label Studio upload; n=0 is honoured after a detector
     change as of 18f5ab3) and pipeline_evaluation.detection_true_positive_threshold=1.01 -- without it a flight whose
     validation recall > 0.8 exits at check_success() BEFORE the report step and silently keeps its stale report.
     Detector changes a1c56496 -> 1968e962 on flights with reviews, so uncertain frames are held out of these reports.
     Overwrites their .prediction_cache (old caches are disposable per project_detection_band_070_final).
Job IDs: (a) 45924470 report-only, 19 July flights. (b) 45924471 JPG_20241219_160100, 45924472 JPG_20241219_164400,
45924474 JPG_20241220_104800, 45924480 JPG_20241220_145900, 45924482 JPG_20260201_093500, 45924493 JPG_20260201_134000,
45924494 JPG_20260202_094800, 45924495 JPG_20260202_122400.
Next: per flight, confirm report dated 2026-10-14 with report_provenance.json; no human row may sit on a box whose
newest annotation is FalsePositive; then build a v4 zip of all 27.
Result (45924470-45924495), checked 2026-10-16: all 9 COMPLETED exit 0:0, but exit 0 hides two failures, both from the
cluster network outage on 2026-10-14 ~14:40-15:00 (NameResolutionError, SLURM controller unreachable):
 - 45924470 report-only: 9/19 July reports regenerated (155800 .. 092800); the last 10 (100400 .. 160300) FAILED at startup
   connecting to Label Studio/Comet. Those 10 reports are still the 2026-10-13 versions WITH the FalsePositive bug.
 - 45924493 JPG_20260201_134000: failed after 50 s in create_sftp_client (throughput rc=1); report still from 2026-05-18.
 - 45924471 JPG_20241219_160100: ran, 0 boxes >= 0.70 on 865 frames and no surviving human species rows -> "No
   predictions", no report (it never had one).
 - 45924472/74/80/82/94/95: reports regenerated 2026-10-14. 104800 held 29 frames after the detector change.
Next: resubmit the 10 July flights (report-only) and 134000 (full, B200).

## 46226882 + 46226883 (were 46226469 + 46226476) — 2026-10-16 — resubmit the outage casualties of 45924470/45924493 — SUBMITTED
Why: finish the all-flights regeneration after the FalsePositive-label fix (see 45924470-45924495).
46226882: report-only for the 10 July flights listed above (one CPU job). 46226883: JPG_20260201_134000 full pipeline on B200,
same overrides as 45924493. Annotations re-pulled and backed up just before submitting.
Next: run the per-flight verification (human rows == corrected annotations, nothing from a rejected box) over all 26
reports, then build the v4 zip.
46226469 FAILED at launch (exit 0:53, no log) and 46226476 was cancelled before it ran: /home/b.weinstein is 100% full
(40G/40G), so SLURM could not create /home/b.weinstein/logs/*.out. Cause: ~25.5 GB of Pylance crash core dumps in
~/.vscode-server/extensions/ms-python.vscode-pylance-2026.4.1/dist/core.MainThread-* (Oct 6, 14, 16 x2); not deleted,
waiting on Ben. Resubmitted as 46226882/46226883 with logs in /blue/ewhite/b.weinstein/BOEM/slurm_logs/.
Result (46226882), checked 2026-10-16: COMPLETED 21m02s, exit 0:0. 10/10 July reports regenerated 2026-10-16 13:03-13:21
(100400 .. 160300), no Traceback/FAILED lines, no "Error processing image" noise this time. Held frames per flight:
100400 41, 113200 9, 125900 23, 132400 14, 142700 1, 145900 8, 101500 48, 121500 18, 141400 10, 160300 29. All 19 July
reports now post-date the FalsePositive fix (9 from 2026-10-14, 10 from today).
46226883 (JPG_20260201_134000, full, B200): RUNNING at check time (1h30m), predicting on 95,796 images (cache skipped,
detector change). Log quiet since 13:02 (no progress bar in the log); report still the 2026-05-18 one.
Result (46226883), checked 2026-10-19: COMPLETED 6h22m, exit 0:0. Re-detected all 95,796 frames on 1968e962/epoch29 @ 0.70:
221 frames / 258 boxes. Report regenerated 2026-10-16 19:21 with report_provenance.json (git e00765d): 833 rows = 575 human +
258 model; 0 frames held (annotations here are train/validation, not review, so nothing to hold). Rollup: 69.0% verified,
8.8% species, 11.4% genus, 3.5% family, 7.3% unresolved. Not in Label Studio (all n=0). No Traceback.
Noise, now visible in output: 64 "Error processing image" lines + 1 failed sample crop, all the "Larus delawarensis/argentatus"
slash-in-filename bug; that class has no sample crop in the PDF. 26/26 reportable flights now post-date the FalsePositive fix.
Next: per-flight verification over all 26 reports, then build the v4 zip; fix the slash in crop filenames (sanitize label).

## (no job) — 2026-10-19 — per-flight verification of all 26 reports + July v4 zip
Verified human rows in every report against the corrected annotations (newest download per frame, rejected box = FalsePositive;
check = each human (image, label) is backed by a non-FalsePositive box, none sits on an all-FalsePositive frame). Scratch script:
/tmp/claude-4736/-blue-ewhite-b-weinstein-src-BOEM/bc051c11-73b9-498c-a36c-6c83a8ed97d1/scratchpad/verify.py
 - 19/19 July flights: CLEAN, human rows == non-FP boxes exactly, 0 orphans, 0 rows on rejected frames.
 - 20260201_093500/_134000, 20260202_094800/_122400, 20241219_164400, 20241220_145900: 0 problems.
 - **JPG_20241220_104800: 21 flagged of 1,912 human rows.** 4 are on frames whose newest annotation is FalsePositive but a
   superseded review CSV (2025-05) still supplies a species ('Anas platyrhynchos', 'Larus argentatus', and numeric junk labels '16',
   '35'). Cause: the pipeline reads train/validation/review dirs separately, so a stale review download is not superseded by a newer
   train FalsePositive for the same frame. 17 more are label-normalisation differences ('Larus delawarensis/argentatus' vs
   'Larus argentatus'), probably benign. NOT fixed; other flights unaffected by this check.
Zip: /blue/ewhite/b.weinstein/BOEM/July2026_flight_reports_20261019_v4.zip — 19 July flights, no fullsize_example.png, 47.8 MB,
integrity test passes. Deliberately July-only (matches v2/v3) so the 104800 rows are not shipped.
Next: decide on 104800 (supersede across dirs in gather_data, or leave); sanitize '/' in crop filenames (select_sample_crops).

## (no job) — 2026-10-19 — report crops: every box, named by box_id (src/report.py, uncommitted)
Why: Ben wants all crops per flight (few enough to be cheap) and a filename that joins to the shapefile and CSV.
select_sample_crops (5 picks, label-only names) replaced by export_crops: one crop per box in reports/<flight>/crops/,
`<box_id:05d>_<label>.png` ('/' in labels -> '-', which also fixes the Larus delawarensis/argentatus crop failures).
box_id (sorted by image, xmin, ymin; 0..n-1) is a column in observations_table.csv, observations_table_with_empty_frames.csv
and predictions.shp. Dropped report.n_sample_crops / n_rare_species / rare_species_min_score and the unused crop_info
plumbing in the PDF. Tested: report_only on JPG_20260712_092800 (7 boxes -> 7 crops, ids match CSV). Its report dir is now the
new layout; the other 25 and the v4 zip still have sample_crops/. box_id is per regeneration, not stable across reruns.
Next: regenerate reports (report_only for July) and rebuild the zip with crops/.

## 46713226 — 2026-10-19 — submit_regenerate_reports.sh '*JPG_202607*' — SUBMITTED
Why: regenerate all July reports with the new per-box crops/ + box_id (see the report-crops entry above). Report-only, one CPU
job (4 cpu, 32 GB, 4 h), serial over the July flights; caches untouched. Annotations re-pulled first: review 425 rows / 336
images / 20 flights, backup 20 new, 0 changed.
Next: check log for FAILED lines; each report should have crops/ (count == rows in observations_table.csv) and no sample_crops/;
then rebuild the zip as v5 (19 flights, no fullsize_example.png).
Result (46713226), checked 2026-10-20: COMPLETED 43m53s, exit 0:0, no Traceback/FAILED. 19/19 July reports regenerated
2026-10-19 15:30-16:11; each has crops/ with file count == observations_table.csv rows (504 total), no sample_crops/.
Zip: /blue/ewhite/b.weinstein/BOEM/July2026_flight_reports_20261019_v5.zip — 19 flights, no fullsize_example.png, 69.7 MB,
770 files, integrity test passes. Crops are per-box tight crops (e.g. ~200-320 px), not full frames.
Next: send v5; v4 (sample_crops layout) is superseded.

## 46884306 — 2026-10-20 — report_only on JPG_20260712_100400 + JPG_20260713_101500 (branch human-reviewed-column) — SUBMITTED
Why: end-to-end test of dropping the score=2.0 sentinel for human rows. Human rows now carry human_reviewed=True and
human_label; their model columns are the model's view captured at Label Studio download (blank for all existing CSVs).
Report score floors apply to model rows only. CSV/shapefile lead with final_label/final_rank/final_score/human_reviewed;
predicted_label -> model_label, source dropped, crop_file added; crops named <image stem>__<box_id>_<final_label>.png;
map draws human rows as squares. 100400 has train+validation+review rows. Baselines (2026-10-19 regen, job 46713226)
copied to the session scratchpad before overwrite. One CPU job, 4 cpu / 32 GB / 1 h.
Next: diff before/after — same row count and human-row count, model-row scores unchanged, final_label == human_label on
every human row, crops count == rows, every crop_file exists.
Result (46884306), checked 2026-10-20: COMPLETED, both flights reported, no Traceback/FAILED. Before/after (baselines from
46713226), keyed on box_id (row set and sort unchanged, so ids align):
 - JPG_20260712_100400: 112 rows before/after, 95 human / 17 model both; model det/cls/label identical; final_label ==
   old consensus on model rows; final_label == human_label == old label on 95/95 human rows, all verified, det/cls blank;
   112 crops == rows, every crop_file exists, crop stem == image stem; shapefile 112 rows; map 95 squares + 17 circles.
 - JPG_20260713_101500: 64 rows, 45 human / 19 model; same checks all pass (45/45).
 - with-empty-frames tables: identical row counts (43,099 / 48,576).
One pre-existing error in the log: the Comet crops.zip writer (src/visualization.py:write_crops) failed on the
'Larus delawarensis/argentatus' label ('/' in filename) -- fixed on the branch, not re-run.
Next: PR human-reviewed-column; after merge, regenerate all flight reports (submit_regenerate_reports.sh).


## 46887085 — 2026-10-20 — submit_regenerate_reports.sh '*JPG_202607*' (branch human-reviewed-column) — SUBMITTED
Why: regenerate all July reports with the human_reviewed / final_label / crop-name / square-marker changes (see 46884306).
Annotations re-pulled first: review 425 rows / 336 images / 20 flights; backup 20 new, 0 changed. First download with
model_* columns: 361/425 boxes carry model_det_score + model_label (the rest hand-drawn); model_cls_score blank on all
(tasks uploaded before the classifier score was stored). Of 309 captured non-FalsePositive boxes, the human kept the
model's species on 142.
Next: check log for FAILED; each report's crops/ count == observations_table.csv rows; human rows now show model
det_score where captured.
Result (46887085), checked 2026-10-20: COMPLETED 32m50s, exit 0:0, no Traceback/FAILED. 19/19 July reports regenerated
in the new layout: 504 rows total (same as 46713226), 373 human-reviewed, 296 of those with a captured model det_score;
every report has crops/ == rows, every crop_file exists, final_label == human_label on all human rows, no sample_crops/.
JPG_20260711_131000 still has no report: no 20260711_131000_captures.csv in metadata_aflight_csvs (pre-existing).
Next: merge human-reviewed-column; rebuild the July zip (v6) from the new layout if it is going out.

## 46895757 → 46895758 — 2026-10-20 — submit_prepare_USGS.sh, then submit_USGS_classification.sh (branch dolphin-species-fold-in) — SUBMITTED
Why: fold the finished dolphin species review (LS 217, 2,033/2,033 crops, 4,267 boxes) into the classifier. Downloaded live to
annotations/dolphin_review/crops/ and backed up (1 new, 0 changed). Labels: Tursiops 2,388, Delphinidae (left at family) 1,420,
Delphinus 181, FalsePositive 144, other ~134. prepare_USGS.apply_dolphin_review overlays them onto family-rank crop-CSV rows by
image_path + IoU>=0.5 (slash labels skipped); test on real CSVs: 3,698/9,644 family-rank rows relabelled (2,202 Tursiops,
152 Delphinus, 141 FalsePositive). Crop CSVs themselves untouched. Pre-run train/test/zero_shot.csv saved to
/blue/ewhite/b.weinstein/BOEM/training/pre_dolphin_fold_20261020/. Classification is afterok on prepare, use_metadata=False.
Next: compare per-class dolphin accuracy and Delphinidae-sp size vs the flat/H-CAST baselines (2b27e044, a3dc30a0).

## 49328441 — 2026-11-03 — submit_regenerate_reports.sh '*JPG_202607*' (download step skipped; branch review-all-small-flights) — SUBMITTED
Why: bring July reports up to date with Label Studio. Annotations pulled and backed up first (review 427 rows / 381 images / 20
flights, vs 425 / 336 on 2026-10-20; backup 20 new, 0 changed, commit 921d0dd). Report-only CPU job, 4 cpu / 32 GB / 4 h,
serial over the July flights. Every July flight's review CSV got a new pull, so all were regenerated rather than diffing.
Next: check log for FAILED lines; crops/ count == observations_table.csv rows; 20260711_131000 expected to lack a report
(no captures csv). Then rebuild the July zip if it is going out.
Result (49328441), checked 2026-11-04: COMPLETED 47m05s, exit 0:0, 0 FAILED lines, no Traceback; last report JPG_20260713_160300 uploaded to Comet.

## 49329504 — 2026-11-03 — submit_USGS_classification.sh (branch flat-drop-delphinidae-sp) — SUBMITTED
Why: "Delphinidae sp" is the parent of Tursiops/Delphinus/Stenella, so as a flat class it cannot be separated from its own
children (46895758: Tursiops 0.12, Delphinus 0.17, Delphinidae sp 0.83). USGS_classification.py now DROPS family-rank dolphin
boxes (DOLPHIN_FAMILY_LABELS) instead of mapping them to "Delphinidae sp"; they stay in the hierarchical model, which still
maps them onto the family head. Other indeterminate classes (Chelonioidea sp, Larus sp, Sterna sp, Aythya sp, Calonectris sp)
unchanged. Same crops/prepare output as 46895757 (dolphin review overlay kept), use_metadata=False.
Next: compare Tursiops/Delphinus/Stenella per-class accuracy and micro/macro vs 46895758 (0.7613/0.6141), 2b27e044 (0.7815)
and a3dc30a0 (0.7564); val sets differ, so then score all on the pinned zero-shot set before any default change.
Result (49329504), checked 2026-11-04: COMPLETED 3h40m, exit 0:0. Micro acc 0.7619, macro precision 0.6183, val_loss 2.98.
  Tursiops 0.82, Delphinus 0.86, Stenella frontalis 0.60 (vs 0.12/0.17 in 46895758 -- expected from dropping the parent class).
  Still 0.0: Mergus merganser, Oceanodroma leucorhoa, Pluvialis squatarola, Pterodroma hasitata, Sterna paradisaea,
  Sternula antillarum, Eudocimus albus, Balaenoptera acutorostrata; Phoca vitulina 0.05. Zero-shot scoring NOT yet done.

## 49330546 — 2026-11-03 — report_sweeps/submit_sweep_hf_19022856.sh — COMPLETED
Why: Ben asked whether the public HF model weecology/deepforest-marine-biodiversity should be updated. The HF weights
(main eb360dc, PR #2 merged 2026-06-18) are tensor-identical (max abs diff 0) to 19022856f861.pl, trained 2026-05-27/28
(10 epochs, 400px patches, init deepforest-tree); production is 1968e962/epoch29 (max abs diff 0.077 vs HF). 19022856 was
never swept on the pinned Feb holdout, so this runs the same threshold_sweep.py recipe as 41840299/41840640.
Caveat: the holdout was only pinned in July; the May-25 train_max_empty_0_25.csv has 3,937 annotated rows from the two holdout
flights, so 19022856 very likely trained on them and its numbers are biased UPWARD (1968e962's train_max_empty_0_10.csv has 0).
Side finding: the CURRENT training/crops/train.csv (2026-10-20) has 22,941 holdout-flight rows (1,302 non-empty) by the
`flight` column (image_path is a timestamp, so image_path filters miss them) — the next detection retrain would leak the holdout.
Output: /blue/ewhite/b.weinstein/BOEM/threshold_sweep_hf_19022856.json.
Next: compare with threshold_sweep_window_end_1968e962_e29.json at 0.70 and at matched precision.
Result (49330546), checked 2026-11-03: COMPLETED 14m14s, exit 0:0, no Traceback. Pinned Feb holdout, 648 frames / 1,229 objects:
  @0.70            box recall  img recall  precision     ceiling (thr 0.05)   max score
  1968e962/e29        57.9%       94.2%      86.6%            71.4%            0.993
  HF 19022856         52.0%       87.2%      89.0%            70.2%            0.974
At matched precision ~85%: 1968e962 @0.60 61.0% box / 98.2% img vs HF @0.60 56.9% / 93.6%. Production wins by ~5-7 points
of recall at equal precision DESPITE HF likely having trained on these flights. Empty-water queue 1.0 img/1k for both at 0.70.
Next: Ben's call on pushing 1968e962/epoch29 to HF (upload_detection_to_hf.py still points at 19022856; model card is empty).

## (no job) — 2026-11-03 — HF PR #3: weecology/deepforest-marine-biodiversity -> 1968e962/epoch29
Ben approved updating the public model after the 49330546 sweep. scripts/upload_detection_to_hf.py (7fb8956) now uploads
1968e962/epoch29 with a model card (scripts/hf_model_card.md) and rewrites config.json label_dict {'Tree':0} -> {'Object':0}
(save_pretrained still emits Tree). Opened as a PR, NOT merged: https://huggingface.co/weecology/deepforest-marine-biodiversity/discussions/3
Verified: load_model(revision="refs/pr/3") gives label_dict {'Object':0} and weights identical (max diff 0) to the production
ckpt; on holdout frame C3_L1_F14_T20260201_135714_760 the HF-format and ckpt models return the same 38 boxes at 0.70.
Previous version stays reachable at revision eb360dc (documented in the card).
Next: Ben to merge PR #3 on HF; tell downstream teams their 0.4/old-model thresholds will not transfer.

## 49349121 — 2026-11-03 — submit_prepare_annotations.sh (--mem=128GB, afterany:49329504, worktree @ b53cd2f) — SUBMITTED
Why: the 2026-10-20 prepare (46895757, via submit_prepare_USGS.sh) used prepare_USGS's hardcoded default holdout
JPG_20260202_094800 + JPG_2023_Dec14 (wrong since 56fb89b), so the pinned holdout JPG_20260202_141900 + JPG_20260201_134000
leaked into training: 22,941 train rows (1,270 with boxes), 70 test rows. b53cd2f pins the default and also drops by flight
column (parent-name matching misses timestamp-named empty frames). PR branch fix-zero-shot-holdout (8bbab20, off main).
Runs from detached worktree /blue/ewhite/b.weinstein/src/BOEM-prep-holdout-b53cd2f (keeps dolphin-review overlay 84b0870)
with UV_PROJECT_ENVIRONMENT=main .venv; waits on classifier 49329504 so its inputs don't change underneath it.
Leaky 10-20 splits backed up to /blue/ewhite/b.weinstein/BOEM/training/pre_holdout_fix_20261103/.
1968e962 (production) predates the leak; its holdout sweep (bd9f717) stands.
Next: verify zero_shot.csv flights == pinned pair, 0 rows of either flight in train/test, totals vs 10-20 (train 666,203);
then remove the worktree. Any detector trained on the 10-20 split has invalid zero-shot numbers (none known).
Result (49349121), checked 2026-11-04: COMPLETED 21m, exit 0:0, clean stderr. zero_shot.csv (22,996 rows) holds only
JPG_20260202_141900 (13,445) + JPG_20260201_134000 (9,551). train 671,944 rows (was 666,203), test 131,568.
Not yet checked: 0 rows of either flight in train/test. Worktree BOEM-prep-holdout-b53cd2f still present.

## 49355098 — 2026-11-03 — submit_new_camera.sh (hpg-b200, 1 GPU, 64GB, 1h) — SUBMITTED
Why: Ben got a single frame from the upgraded camera hardware (Box share 564c8y290etbxnlqlke5tl6k41b90stp, "Gull Parent Image.jpg",
13400x9528 vs the old ~6464x4852) and wants to see current detector 1968e962/epoch29 + classifier a3dc30a0 + H-CAST output on it.
Image: /blue/ewhite/b.weinstein/BOEM/imagery/new_camera_gull_parent/Gull_Parent_Image.jpg (no EXIF, so no metadata lookup; use_metadata=false).
scripts/predict_new_camera.py reuses Pipeline.run()'s loaders + generate_pool_predictions with the Hydra config; no Label Studio/Comet/cache writes.
Detector run down to 0.30 so the new-camera score distribution is visible; `in_pipeline` marks rows >= predict.min_score 0.70.
Output: /blue/ewhite/b.weinstein/BOEM/new_camera_test/ (predictions.csv, *_overlay.jpg).
Caveat: patch_size 1000 px on a different GSD/optics, so object size in patches differs from training.
Next: check result, look at overlay.
Result (49355098), checked 2026-11-03: COMPLETED 1m04s, exit 0:0, no Traceback. One frame, 3 boxes >= 0.30, 1 >= 0.70.
  Box 0 (score 0.849, 126x323 px, a flying gull seen in overlay): crop = Larus delawarensis 0.975 (calibrated); H-CAST species Larus marinus 0.224, genus Larus 0.265, family "Delphinidae" 0.515 (incoherent, low-confidence).
  Boxes 1-2 (scores 0.42/0.33, 37x13 and 37x30 px, sub-floor): tiny features near a buoy; crop labels Ardea alba / Fulmarus glacialis at 0.14-0.22 are junk. The orange buoy itself was not detected.
Next: Ben to judge; more frames from the new camera needed before saying anything about 0.70 or patch_size 1000 transferring.

## 50448840 — 2026-11-09 — submit_regenerate_reports.sh '*JPG_202607*' (branch main) — SUBMITTED
Why: Ben's annotator reports the next round of review annotations is complete in Label Studio. Pulled first: review 592 new
rows / 511 images / 20 flights (was 427 / 381 on 2026-11-03); backup 20 new, 0 changed, committed as 120e6da. Report-only CPU
job, 4 cpu / 32 GB / 4 h, serial over the July flights (same as 49328441).
Next: check log for FAILED lines; crops/ count == observations_table.csv rows per report; 20260711_131000 expected to lack a
report (no captures csv). Then rebuild the July zip if it is going out.

## 52028210 — 2026-11-19 — submit_USGS_classification.sh (branch flat-drop-genus-sp @ c0527d1) — SUBMITTED
Why: Ben: the flat classifier must not predict Larus sp / Sterna sp / Aythya sp / Calonectris sp — those are parents of
their own species classes (same defect as Delphinidae sp, fixed in 49329504) and belong only in the hierarchical model.
Chelonioidea sp is the one allowed indeterminate class. USGS_classification.py now DROPS every "A/B" label instead of
mapping it to "Genus sp", and asserts no " sp" class other than Chelonioidea sp survives. Prompted by a report that
Royal Terns were being conflated with a generic tern class. NB: "Sterninae"/"Sterna"/"Thalasseus" single-token labels
(~26k raw rows) were already dropped by the two-word filter and still are; Sterninae was never a flat class.
Inputs identical to 49329504 (same training/crops from 49349121, use_metadata=False), so the only change is the label set.
Expected 74 -> 70 classes (d522a098 minus the four Genus sp).
Next: confirm class list in log; compare per-class acc vs 49329504/d522a098 (micro 0.7619, macro prec 0.6183), esp.
Thalasseus maximus, Sterna hirundo/forsteri, Larus spp., Aythya affinis; then pinned zero-shot before any production swap
(production finetune.yaml is still a3dc30a0). Don't switch branches in the repo dir until the job starts.

## (no job) — 2026-11-19 — pelican / great egret campaign uploaded to Review (LS 197)
Why: a3dc30a0's worst well-sampled confusion: Pelecanus occidentalis val recall 0.24, 54/100 -> Ardea alba (6 val crops,
63 predicted); July field recall 9/37. Ben chose predictions + val crops, zero-shot holdout flights excluded.
Uploaded (run on c0709a-s9, not sbatch): 9 survey frames via `upload_cached_predictions_to_review.py --labels
"Pelecanus occidentalis" "Ardea alba" --include-gulls --exclude-flights JPG_20241220_104800 JPG_20260202_141900
JPG_20260201_134000` (July pelican/egret frames were already reviewed, so skipped; holdout skip drops 71 boxes / 67 on 141900);
56 UBFAI crop tiles / 485 USGS boxes via new `upload_confusion_crops_to_review.py` on
classifier_confusion_a3dc30a0_predictions.csv (116 val crops touching either class; whole tile uploaded, comet_id
confusion_qc_a3dc30a0). LS 197 live: 511 -> 576 tasks, 65 unlabeled, all preannotated.
Next: when annotated, download + backup_annotations.py; compare human labels vs USGS labels on the 56 tiles (label noise?)
and vs a3dc30a0 calls; then decide whether the pelican/egret fix is labels or more crops.
Result (52028210), checked 2026-11-19: COMPLETED 3h14m, exit 0:0. Checkpoint a1d526df310a488599abd78aa43ef8ba (buffer_30),
72 classes; only indeterminate class is Chelonioidea sp. vs d522a098: removed Aythya/Calonectris/Larus/Sterna sp, added
Egretta thula + Haliaeetus leucocephalus (split-threshold churn). 35,727 'A/B' crops dropped. Micro acc 0.7610 (was 0.7619),
macro precision 0.6357 (was 0.6183), val_loss 3.69 (was 2.98). Thalasseus maximus 0.92, Sterna hirundo 0.80, S. forsteri 0.95,
Larus delawarensis 0.08 (!), L. argentatus 0.78, L. marinus 0.82. REGRESSION: Tursiops 0.30 / Delphinus 0.45 / Stenella 0.33
(49329504: 0.82 / 0.86 / 0.60). Val sets differ (the dropped crops reshuffle the parent-image split), and 49329504's log is
gone from ~/logs, so per-class deltas other than the ones recorded above can't be checked.
Next: confusion matrix on a1d526df val (submit_classifier_confusion.sh) to see where dolphins and L. delawarensis go; pinned
zero-shot vs a3dc30a0/d522a098 before any production change.

## 52095705 — 2026-11-20 — submit_classifier_confusion.sh a1d526df310a488599abd78aa43ef8ba — SUBMITTED
Why: Ben asked to put a1d526df into the pipeline. classification_model.temperature (5.6136) is a3dc30a0-only and the
review thresholds sit on the calibrated scale, so the checkpoint and its own fitted T must change together. Also gives
the val confusion matrix needed to see where Tursiops/Delphinus/Stenella and Larus delawarensis go (52028210 regression).
Next: copy fitted T into finetune.yaml with the checkpoint; check whether the val-quantile thresholds in boem_config.yaml
need re-deriving.
Result (52095705), checked 2026-11-20: COMPLETED, exit 0:0. Fitted T = 5.1651 (ECE 0.204 -> 0.071, NLL 3.104 -> 1.111,
acc 0.7610; AUROC 0.784 raw -> 0.768 scaled). Confusion: Larus delawarensis 85/100 val -> Chroicocephalus philadelphia
(dropping the 'delawarensis/argentatus' crops gutted the class); Tursiops 27 val crops (-> Morus bassanus x6, Bucephala x4),
Delphinus 20 (-> Balaenoptera physalus x6), Stenella 6 -- small val counts, so the dolphin drop is noisy.
PROMOTED at Ben's request: finetune.yaml -> a1d526df + T 5.1651. Calibrated thresholds (0.12 / 0.07 / review band) kept:
calibration is what makes them portable, ECE matches a3dc30a0's. Loaded via Hydra config: 72 classes, only Chelonioidea sp.
Full-flight caches are stamped by classifier+T, so every flight re-predicts on its next run.
Next: pinned zero-shot vs a3dc30a0; decide whether to restore L. delawarensis crops (e.g. keep 'A/B' crops only when
both halves share a species class we keep -- not possible for a genus pair) or accept it.

## 52121223 → 52121224 / 52121225 → 52121226 — 2026-11-20 — USGS 11-20 manifest refresh: prepare, then detection + flat + H-CAST (branch flat-drop-genus-sp) — SUBMITTED
Why: Ben: new USGS annotations delivered; full detection + classification retrain. USGS re-delivered all 15
`UBFAI Data Collection/annotation_aws/*_annotation_manifest.csv` on 2026-11-20 15:47 (prepare_USGS reads only this top
level; the nested annotation_aws/annotation_aws/ is the 07-28 copy). Human (private.*) rows 441,542 / 71,798 imgs (07-28)
-> 507,657 / 76,922 imgs; key-diff +41,674 boxes on 6,421 images, 0 removed, created 2026-06..2026-11-02 (202108 18.7k,
202202 9.0k, 202306 5.1k, 202501 3.5k, nyserda 2.9k). All labeled images resolve in the flattened imagery dir (107,385).
LS review pull 93b7567 already backed up (--check: 0 new, 0 changed).
Gap fixed before submit: submit_prepare_annotations.sh never passed --regenerate-crops (now does; mem 64->128GB per
49349121), and _regenerate_ubfai_crops skips images with an existing crop CSV, so new boxes on already-cropped images
would be lost. 1,233 such stale crop CSVs MOVED (not deleted) to
/blue/ewhite/b.weinstein/BOEM/training/pre_usgs_refresh_20261120/stale_crop_csvs/ (+ stem list), so they re-cut.
13,326 labeled images had no crop CSV (5,188 new + 8,138 July-labeled never cropped). Pre-run train/test/zero_shot.csv
copied to the same dir. Zero-shot pinned JPG_20260202_141900 + JPG_20260201_134000.
Chain: prep 52121223 -> detection 52121224 (afterok) + flat 52121225 (afterok, use_metadata=False, drops A/B labels)
-> H-CAST 52121226 (afterok flat; auto-picks the newest usgs_train_split.csv = flat run's split, writes run_<jobid>).
Don't switch branches in the repo dir until all four have started.
Next: verify train/test/zero_shot totals vs 11-03 (train 671,944 / test 131,568 / zero_shot 22,996), stale CSVs
regenerated with the new boxes, 0 rows of holdout flights in train/test. Nothing promoted automatically.
Result (52121223), checked 2026-11-20: COMPLETED 43m37s, exit 0:0. 507,657 human rows / 76,922 imgs, 0 missing images.
  Cropped 14,559 images: 14,519 ok, 40 failed -- 39 "no overlapping annotations" (1-3 boxes each, ~50 boxes, fall in no
  tile; mostly single Artificial/Unknown/Morus boxes) + 1 truncated JPG 331855-0525182117098-CAM3 (from the 2026-05-04
  delivery, not this one; 1 Cheloniidae box lost). 1,233 stale re-cuts: 27,163 -> 38,389 boxes (new labels landed).
  train 758,336 rows / 484,640 boxes / 490,266 tiles (216,572 w/ boxes, 273,694 empty)   [11-03: 671,944 / 406,232 / 443,008]
  test  134,176 rows /  22,278 boxes / 122,917 tiles ( 11,019 w/ boxes, 111,898 empty)   [11-03: 131,568 / 19,753 / 120,843]
  zero_shot 22,996 / 1,258 / 22,680 -- unchanged, only the two pinned flights; 0 holdout rows in train/test (flight + path).
  Downstream 52121224 / 52121225 now pending on Priority (GPU queue).
Result (52121225, flat), checked 2026-11-20: COMPLETED 3h21m, exit 0:0, clean stderr. Checkpoint
  buffer_30/0139af8cad264f569519cd06074acd66.ckpt (+ split CSVs). Pool 225,959 crops (a1d526df: 187,420), 41,693 parents,
  38,750 A/B dropped, 73 classes (+Calidris maritima, -Egretta thula vs a1d526df). Train balanced to 47,600, val 3,972.
  Micro acc 0.7822 (a1d526df 0.7610), macro prec 0.6411 (0.6357), val_loss 2.59 (3.69). VAL SETS DIFFER -- not comparable
  until scored on a common set. Larus delawarensis 0.68 (a1d526df 0.08: the new USGS gull labels restored it), Delphinus 0.90
  (0.45), Tursiops 0.38 (0.30), Stenella frontalis 0.20 (0.33). Still 0.0: Anas strepera, Ardea herodias, B. acutorostrata,
  Branta bernicla, Haliaeetus, Pluvialis squatarola, Pterodroma hasitata, Sterna dougallii. Not promoted.
  H-CAST 52121226 started 20:50 on this split: 72/51/21 heads (Columba livia not in taxonomy.json -- known since 08-20,
  21 train / 13 val rows), ~29 min/epoch -> ~48h for 100 epochs, inside 72h.
  Detection 52121224 at 20:45: epoch03 val_cls 0.1131, ~47 min/epoch -> all 30 epochs would end ~17:10 on 11-21 vs the
  24h limit at 17:23. TIMEOUT would fail afterok and leave YOLO compare 52121265 never starting.
Result (52121226, H-CAST), checked 2026-11-23: COMPLETED 2026-11-22 15:29, 1d18h40m, all 100 epochs, exit 0:0, stderr only
  warnings. Trained on the 0139af8c split (train 210,906 incl. 163,327 higher-taxon rows, val 3,972), heads 72/51/21.
  Best Species@1 77.37 (ep97; Species@5 93.2, Genus@1 81.8, Family@1 87.9). Production run_40306075: 77.56 / ~94 / ~84 / ~91
  on the 2b27e044 val with 72/50/18 heads -- DIFFERENT val set and hierarchy, not comparable. Head-to-head on the new val is
  LEAKY in production's favour: 2,373 of 3,985 0139af8c val BOXES (image_path + coords) are in the 2b27e044 train split
  (2,639 share a tile, 3,096 a parent frame) -- the 11-20 refresh re-split from scratch. Each split is clean on its own at
  box level (2b27e044 0 boxes, 0139af8c 8 -- same box, conflicting labels), but ~250 tiles / ~1,000 parent-frame rows sit on
  both sides of each split (neighbouring birds in one frame), so both val scores are somewhat optimistic.
  Checkpoint output/usgs_hier/run_52121226/best_checkpoint.pth; no species.csv built yet. Not promoted.
Next: build species.csv (build_hcast_label_csv.py off the 0139af8c split); score both on a common set before promoting.

## 52121265 — 2026-11-20 — submit_compare_yolo26_refresh.sh, afterok:52121224 (hpg-b200, 1 GPU) — SUBMITTED
Why: Ben: when the 11-20 refresh detector (52121224) finishes, redo the YOLO26s comparison (51996709/51998927, branch
yolo26-comparison). YOLO26s and 1968e962 JSONs in /blue/ewhite/b.weinstein/BOEM/yolo26_comparison/ are reused as-is
(same pinned holdout JPG_20260202_141900 + JPG_20260201_134000, IoU 0.4, 2000-frame queue sample); only the new
detector is swept, same threshold_sweep.py args as 1968e962. Job locates the run's checkpoint dir as the single
training/checkpoints/<id>/ with epoch ckpts newer than the det job's start (exits if not exactly 1), picks min
val_cls epoch (dry-run on 1968e962 reproduces epoch29), then --report on all three.
Not redone: per_object_hits.csv / disagreement_examples/ (ad hoc in the other chat, no committed script).
Next: compare new vs 1968e962 vs YOLO at 0.70 and matched precision; zero-shot holdout numbers only (not validation).
Update 2026-11-21 09:15: detection 52121224 at epoch18 (val_cls 0.0902, still improving 0.001/epoch, ~47.5 min/epoch) ->
  epoch29 ends ~17:10, then post-fit validation images + full zero-shot validate, vs the 24h limit at 17:23 -> TIMEOUT
  near-certain. `scontrol update TimeLimit` denied (user). Dependency changed afterok -> afterany:52121224 so the compare
  still runs on the saved per-epoch ckpts (min val_cls); it exits if it can't find exactly one new ckpt dir.
  Consequence: the detection job's own post-training zero-shot metrics will likely be missing from its log/Comet;
  the threshold_sweep in 52121265 is the zero-shot number of record anyway.
Result (52121224, detection), checked 2026-11-22: TIMEOUT at 24h as predicted, after all 30 epochs were saved (epoch29
  at 17:19). Comet c6ecec12e078416c9fe645c89bc418cf. Best val_cls epoch27 0.0867 (1968e962 e29 0.0899, different test sets).
  Post-fit zero-shot validate in the job's own log never ran (killed). ~48 min/epoch: next detection run needs >24h or
  fewer epochs / a resume -- the ewhite-b QOS allows up to 4 days.
Result (52121265, YOLO compare), checked 2026-11-22: COMPLETED 18m50s, exit 0:0. Swept c6ecec12/epoch27 on the same
  648 frames / 1,229 objects, IoU 0.4, 2000-frame queue. ZERO-SHOT (pinned holdout) box recall / precision / image recall / queue img per 1k:
    @0.70  c6ecec12 59.0 / 85.4 / 96.2 / 1.5   1968e962 57.9 / 86.6 / 94.2 / 1.0   YOLO26s 38.0 / 83.4 / 65.0 / 2.0
    matched ~87% prec: c6ecec12@0.75 57.4 / 87.2   1968e962@0.75 56.0 / 88.0
    @0.30  c6ecec12 65.1 / 73.9, queue 26 img/1k   1968e962 66.2 / 75.1, queue 70.5 img/1k
  New detector ~= production on zero-shot (+1.1 recall / -1.2 precision at 0.70; same curve within ~1.5 pts), both beat
  YOLO26s by ~20 recall points. Notable: far fewer unscreened-queue hits at 0.2-0.5 (128 vs 204 img/1k at 0.20).
  Not promoted. Validation (in-distribution) recall for c6ecec12 not measured -- the job died before its own eval.

## 52155608 — 2026-11-20 — submit_classifier_confusion.sh 0139af8cad264f569519cd06074acd66 — SUBMITTED
Why: Ben: promote the 11-20 refresh flat classifier 0139af8c (52121225) into the pipeline. Checkpoint and its own fitted
temperature must change together (calibrated review thresholds), same procedure as a1d526df / 52095705.
Next: copy fitted T + checkpoint into finetune.yaml and the T comment in boem_config.yaml; verify Hydra load.
Result (52155608), checked 2026-11-20: COMPLETED 56s, exit 0:0. Fitted T = 4.4675 (ECE 0.178 -> 0.048, NLL 2.321 -> 0.914,
  acc 0.7822 unchanged; AUROC 0.826 raw -> 0.806 scaled). Outputs classifier_confusion_0139af8c_{matrix,predictions}.csv + logits.npy.
PROMOTED at Ben's request: finetune.yaml -> 0139af8c + T 4.4675; boem_config.yaml T comment updated. Calibrated thresholds
  kept (same rationale as a1d526df; ECE now lower). Verified via Hydra compose + load: 73 classes, only Chelonioidea sp,
  temperature active. Full-flight caches are stamped by classifier+T, so every flight re-predicts on its next run.
  Production H-CAST (run_40306075 species.csv) cannot name 6 flat classes: Calidris maritima, Columba livia, Eudocimus albus,
  Fregata magnificens, Haliaeetus leucocephalus, Sterna dougallii -> read as "H-CAST does not support" until 52121226 lands.
Next: pinned zero-shot classifier comparison vs a1d526df (val splits differ); promote H-CAST 52121226 when it finishes.

## 52339590 — 2026-11-22 — submit_eval_detection.sh c6ecec12/epoch27 (hpg-b200, 1 GPU) — SUBMITTED
Why: Ben: run the validation the detection job (52121224) never reached before TIMEOUT. New scripts/eval_detection_checkpoint.py:
VALIDATION (in-distribution) on test_max_empty_0_25.csv -- the exact file the run monitored (14,692 tiles) -- via
DeepForest validate() (training-time definition, score_thresh 0.4) + box recall/precision at 0.4-0.9 from one predict pass.
Not zero-shot (that's 52121265). 1968e962 deliberately NOT scored on it: the 11-20 split reshuffled parents, so its training
images can sit in this test set (leaky).
Next: record validation box recall @0.70 next to zero-shot 59.0% -- two labelled numbers, never merged.
Result (52339590), checked 2026-11-22: COMPLETED 9m38s, exit 0:0. validate() (pooled, score_thresh 0.4): VALIDATION box recall
  0.680, box precision 0.953, empty-frame acc 0.996, val_classification 0.0867 (matches the training log, so same file/model).
  The per-threshold table was WRONG METRIC: evaluate_boxes' box_recall is a mean of per-tile recall (one-bird tiles outvote
  flocks), e.g. 90.7% at 0.4 vs pooled 68.0%. Discarded; script fixed to pooled TP/GT and resubmitted (below).

## 52339591 — 2026-11-22 — submit_benchmark_detection_training.sh (hpg-b200, 1 GPU, 32 CPU) — SUBMITTED
Why: Ben: optimization review -- 52121224 ran 1 B200 / 8 CPU at ~48 min/epoch (240,635 tiles -> ~84 img/s) and timed out.
sacct: TotalCPU 7d12h over 24h on 8 cores = CPUs ~94% busy -> suspected DataLoader-bound (1000px PNG decode + CPU kornia
augs; DeepForest loader has no pin_memory / persistent_workers). New scripts/benchmark_detection_training.py times (A) the
loader alone at 8/16/24/32 workers and (B) GPU-only train steps on resident batches, fp32/TF32 vs fp16 autocast.
Quota context: ewhite QOS = 10 GPUs / 152 CPUs group-wide, MaxWall 31d (ewhite-b burst has gpu=0); the 24h limit was ours.
Next: pick GPUs x workers so loader >= GPU rate; then multi-GPU DDP via the existing devices>1 path in USGS_backbone.py.
Result (52339591), checked 2026-11-22: CANCELLED by SIGTERM at 1h20m (not by me, Reason None, before the 32-worker point).
  B200 GPU-only train step (batch 64, resident data): fp32/TF32 197.3 img/s (20.3 min/epoch), fp16 autocast 192.4 (no gain).
  DataLoader only: 8 workers 107.5 img/s (37.3 min/epoch), 16 -> 238.8, 24 -> 383.7 (~15-16 img/s per worker, ~linear).
  => 52121224 (8 workers, ~84 img/s end-to-end) was LOADER-BOUND; the GPU sat ~55% idle. One B200 needs ~14 workers to stay fed.

## 52344877 — 2026-11-22 — submit_eval_detection.sh c6ecec12/epoch27, pooled metrics — SUBMITTED
Why: rerun of 52339590 with the per-threshold table fixed to POOLED box recall/precision (matched GT / all GT), the
definition threshold_sweep.py's zero-shot numbers use; also saves the predictions CSV next to the checkpoint.
Next: report VALIDATION recall @0.70 beside ZERO-SHOT 59.0% (52121265), labelled separately.
Result (52344877), checked 2026-11-22: COMPLETED, exit 0:0. VALIDATION (in-distribution, test_max_empty_0_25.csv: 14,692 tiles,
  11,019 with boxes, 22,278 boxes), POOLED box recall / precision, IoU 0.4:
    0.40 84.0 / 92.0   0.50 74.8 / 94.5   0.60 61.6 / 96.4   0.70 45.7 / 97.9   0.80 30.7 / 99.1   0.90 18.3 / 99.4
  vs ZERO-SHOT @0.70 (52121265): 59.0 / 85.4. Validation recall is LOWER: val tiles are dense USGS flocks (2.0 boxes/tile),
  where low-score crowding bites; precision is higher because those labels are exhaustive.
  Predictions: .../c6ecec12e078416c9fe645c89bc418cf/epoch27-val_cls0.0867.test_max_empty_0_25_predictions.csv
  WHY validate() said 0.680: DeepForest RecallPrecision.compute = sum(per-tile recall over tiles WITH boxes) / ALL tiles, so
  empty tiles count as recall 0 -> 0.907 (per-tile mean) x 11,019/14,692 = 0.680. Every training-log "box_recall" is capped
  at (1 - empty fraction) and is not box recall. Use threshold_sweep.py / eval_detection_checkpoint.py pooled numbers only.

## (no job) — 2026-11-22 — detection submit script resized: 1 B200 / 16 CPU / 16 workers / 120GB / 48h
Why: Ben chose the 1-GPU/16-CPU option from the 52339591 review for future detection runs. Same model/batch/lr/epochs, so
results stay comparable with c6ecec12; expected ~22 min/epoch (was ~48). 4-GPU DDP not adopted (would change effective
batch 64 -> 256 and need lr re-tuning). Mem 80 -> 120GB: 52121224 peaked 70GB at 8 workers.
Next: on the next detection run, confirm epoch time ~22 min and MaxRSS < 120GB.
Upstream (2026-11-22): filed weecology/DeepForest#1479 (as Claude, no PR, at Ben's request). Empty-frame denominator
already fixed on DeepForest main (d32560f1) but not in v2.1.0, our pin; per-image mean (vs pooled) still on main.

## (no job) — 2026-11-22 — three-way zero-shot comparison c6ecec12 vs 1968e962 vs YOLO26s (CPU, local)
Why: Ben: update the YOLO26 comparison (51996709/51998927, 52121265) with the 11-20 refresh detector, and replace the
ad hoc per_object_hits.csv / disagreement_examples/ with a committed script. New scripts/compare_detectors_holdout.py
re-matches the three saved *_labelled_boxes.csv (no inference) and reproduces each sweep JSON's TP/FP exactly at all 21
thresholds before writing. Outputs: /blue/ewhite/b.weinstein/BOEM/yolo26_comparison/three_way/ (old ad hoc files kept;
note the old per_object_hits.csv "prod" column was 1968e962 @0.55, not 0.70).
Result: ZERO-SHOT pooled recall/precision @0.70: c6ecec12 59.0/85.4, 1968e962 57.9/86.6, YOLO26s 38.0/83.4. At matched
  precision c6ecec12 ~= 1968e962 within 1.5 recall pts (both ~20-35 pts over YOLO), with 2-9x fewer unscreened-queue
  frames at 70-83% precision. c6ecec12 gain is non-birds (38.7 vs 28.4% hit, mostly Delphinidae) and >90px objects;
  dense flocks (>20/frame) 12-15% for all. Of the 59% recall gap, much is box fit: a >=0.70 box centred inside the GT
  box exists for 79.3% (c6ecec12) / 74.9% / 47.5% of objects (sensitivity only). 151 GT objects overlap another GT box
  at IoU>0.5 (184 same-annotator pairs) -- not resolved whether duplicates or packed animals.
Next: decide whether to promote c6ecec12; consider re-scoring GT box fit (loose boxes) before trusting absolute recall.

## 52348607 — 2026-11-22 — submit_review_load.sh (hpg-b200, 1 GPU, 16 CPU, 12h) — SUBMITTED
Why: Ben asked what dropping the detection threshold 0.70 -> 0.40 would cost reviewers (his intuition: 0.60). Validation
empties can't answer it (1000px tiles not frames; human-empty LS tiles, capped at 25%; older USGS surveys), and the July
caches are cut at 0.70. New scripts/review_load_by_threshold.py: 250 random frames per July 2026 flight (5,000 of 533,876,
seed 0), re-predicted at a 0.40 floor with 1968e962/e29 (production) and c6ecec12/e27 through the pipeline's own
generate_pool_predictions (production CropModel 0139af8c + T 4.4675 + H-CAST run_40306075), then human_review() at
0.40..0.70: review frames/boxes, auto-annotated, ignored, scaled x106.8 to the survey. Outputs in
/blue/ewhite/b.weinstein/BOEM/review_load_by_threshold/. Prior anchor (a09c6933, Aug): July 0.40 -> 19,008 frames /
41,739 boxes vs 0.70 -> 360 / 388.
Next: report review frames at 0.60 vs 0.70 for both detectors; spot-check what the 0.60-0.70 band holds (real vs foam).
Result (52348607), checked 2026-11-23: COMPLETED 41m44s, exit 0:0, MaxRSS 17.7GB. 5,000 July frames (seed 0), x106.8 to the
  533,876-frame survey. Review frames / review boxes (sample -> survey), human_review() at each threshold:
    thr    1968e962 (production)              c6ecec12
    0.40   230 / 286 -> 24,558 / 30,538       106 / 116 -> 11,318 / 12,386
    0.50    64 /  70 ->  6,834 /  7,474        38 /  42 ->  4,057 /  4,485
    0.60    12 /  12 ->  1,281 /  1,281        17 /  20 ->  1,815 /  2,136
    0.70     6 /   6 ->    641 /    641         8 /  10 ->    854 /  1,068
  0.60 costs ~2x the 0.70 review load (both detectors); 0.40 costs ~13-38x. c6ecec12 flags fewer low-score frames
  (0.40: 125 vs 291 frames with any box) but slightly more at 0.60-0.70. CAVEAT: only 6-18 sample frames at >=0.60, so the
  survey numbers there carry roughly +/-40% sampling error; the Aug anchor (a09c6933, 360 frames @0.70) is in range.
  Outputs: /blue/ewhite/b.weinstein/BOEM/review_load_by_threshold/{summary,predictions}_*.csv
Next: spot-check the 0.60-0.70 band boxes (real birds vs foam/glint) before choosing 0.60; larger sample if the
  0.60 vs 0.70 difference has to be pinned down.

## (no job) — 2026-11-23 — PROMOTED detector c6ecec12/epoch27; detection gates 0.70 -> 0.60
Why: Ben, after 52348607 (review load) and 52121265/52344877 (zero-shot / validation). boem_config.yaml:
detection_model.checkpoint -> c6ecec12e078416c9fe645c89bc418cf/epoch27-val_cls0.0867.ckpt; predict.min_score,
active_learning.min_detection_score, human_review.min_detection_score, active_testing.min_score all 0.70 -> 0.60.
Expected July review load at 0.60 for c6ecec12: ~1,815 frames / 2,136 boxes (vs 854 / 1,068 at 0.70), +/-40%.
Pool caches are keyed on detector checkpoint and min_score, so every flight re-predicts on its next run.
Next: eyeball the 0.60-0.70 band for foam on the first re-run July flight.

## 52487621 — 2026-11-23 — submit_high_loss_tiles.sh c6ecec12/epoch27 (hpg-b200, 1 GPU, 16 CPU) — SUBMITTED
Why: Ben: clean the training data -- find the 100 highest-loss tiles across the detector's training and validation
tiles and post them to Label Studio for annotators. New scripts/find_high_loss_tiles.py: the training loss itself
(RetinaNet focal classification + box regression), per tile, no augmentation, BatchNorm frozen, on
train_max_empty_0_10.csv (the file c6ecec12 trained on) and test_max_empty_0_25.csv (its validation file).
Verified on 6 tiles that the per-tile losses average exactly to torchvision's batch loss.
Output: /blue/ewhite/b.weinstein/BOEM/high_loss_tiles/tile_losses.csv (all tiles, ranked).
Next: `find_high_loss_tiles.py upload --per-split 50 --dry-run` (Ben 11-23: 50 train + 50 val, ranked within split), then upload to the Review project (comet_id
high_loss_c6ecec12; GT species in the dropdown). Train and val ranked together, so val (unseen) may dominate --
check the split mix before uploading.
Result (52487621), checked 2026-11-23: COMPLETED 41m14s, exit 0:0, but TRAIN LOSSES ALL 0 -- script bug: the loss hook was
  re-wrapped for the second split, so train losses chained into the val list. Val (14,692 tiles) is valid: mean 0.223,
  p99 1.154, max 11.185. Bad file kept as tile_losses_52487621_train_zero.csv. Fixed (wrap once + assert non-zero), rerun below.

## 52490803 — 2026-11-23 — submit_high_loss_tiles.sh c6ecec12/epoch27, rerun after the train-zero fix — SUBMITTED
Why: rerun of 52487621 with the hook bug fixed. Val should reproduce 52487621's val numbers exactly.
Next: upload --per-split 50 --dry-run, show Ben, then upload to Review.
Result (52490803), checked 2026-11-23: COMPLETED 40m28s, exit 0:0. Val reproduces 52487621 exactly (mean 0.223, max 11.185).
  Train 240,635 tiles: mean loss 0.265, p99 1.154, max 8.48 -- train mean is HIGHER than val (0.223): the model does not fit
  its own training tiles better than held-out ones (matches the dense-flock chat's underfitting finding, job 52491503).
  Output /blue/ewhite/b.weinstein/BOEM/high_loss_tiles/tile_losses.csv (all 255,327 tiles, ranked).
UPLOADED 2026-11-23: top 50 train + top 50 val (ranked within split, tiles already in LS skipped) -> "Bureau of Ocean
  Energy Management - Review", comet_id high_loss_c6ecec12, 102 GT boxes as preannotations on 81 tiles, 19 tiles with no
  GT boxes (model fires confidently there: likely missed animals). Leaders are mostly 1-box tiles with large
  classification loss (an unlabelled object the model detects, or a box on nothing). List:
  /blue/ewhite/b.weinstein/BOEM/high_loss_tiles/top50_per_split_uploaded.csv
Next: pull with the pull-annotations skill when done; corrected tiles return as Review annotations and do NOT replace
  the original rows in train/test CSVs -- gather/prepare_USGS must prefer the reviewed version before the next retrain.

## 52491391 -> 52491503 — 2026-11-23 — submit_dense_flock_phase0.sh c6ecec12/epoch27 (hpg-b200, 1 GPU, 16 CPU, 6h) — SUBMITTED
Why: Ben: find out whether dense-flock under-detection comes from architecture, training data or augmentation.
Offline baseline (no job, saved 52344877 predictions; new scripts/density_strata.py): VALIDATION pooled recall @0.70 falls
1 bird/tile 61% -> 3-5 42% -> 11-20 30% -> 21-50 27% -> >50 9% (6 tiles), precision 95-98% at every density; matched-TP
median score 0.79 -> 0.63. Holds within box-size bands and within each of the 6 largest sources. Anchor starvation
cleared: torchvision matcher on 2,800 train tiles gives 0-1% (single) vs 1-4% (dense) GT with zero positive anchors.
NMS 0.05 cleared: 3-5% of GT overlap a neighbour > IoU 0.05 (except >50 tiles, 18%). Batch composition already
saturated (train is 90% non-empty). Separate size effect: 18-35px birds get ~3 positive anchors vs 20-30 above 35px.
This job (scripts/dense_flock_phase0.py, all VALIDATION tiles, nothing zero-shot):
  0a paste test: 300 single-bird targets (base score >= 0.3), k = 0/2/5/10/20/40 chips pasted near (real-flock spacing,
     3.0 box sides), far (>= 300px) or background-only. Chips from OTHER tiles of the target's own parent frame; first
     smoke used cross-survey chips and was all paste artifact (brown rectangles on blue water) -- fixed before submit.
  0b label audit: unmatched >= 0.5 predictions on all 590 val tiles with >= 6 birds vs 300 single-bird tiles; separates
     loose GT boxes (IoU 0.05-0.4) from no-GT-nearby; contact sheets in phase0/0b_sheets/.
  0c full val re-predicted at 800 (production), 1000 (native), 1200 (upsampled), and NMS 0.2; density strata each.
  0d (added): same strata on TRAINING tiles (<= 1000 per stratum, seed 0). Low dense recall on fitted tiles = cannot fit
     flocks (capacity / conflicting labels), not too few dense examples. CPU smoke (4 tiles/stratum): @0.70 21-50 19%, >50 4%.
52491391 CANCELLED while pending to add 0d; resubmitted as 52491503.
Also found: the external dense sets are mostly TRAINING frames -- Feb 2022 cap-probe frames 1,053 of 1,108 share a
  bname_parent with train (43 with val), flock_dataset test 44 of 80. Only the non-train remainder (55 / 36 frames) can
  score fine-tuned arms, and it is validation-like (same flights), not zero-shot.
Outputs: /blue/ewhite/b.weinstein/BOEM/dense_flock/phase0/
Read: near-k score drop with flat far/background -> learned local-context suppression (H3 or H2-taught); 0b mostly real
  birds -> missing labels (H2); 0c res gain concentrated in dense strata -> resolution/size lever.
Next: Phase 1 fine-tune arms (random / >= 6 birds / density-weighted sampler) from c6ecec12, fixed steps, 3 seeds, scored
  per stratum at matched precision (0.978) with density_strata.py.
Interim result (52491503, 0a/0b/0d), checked 2026-11-23 (0c still running):
  0d TRAINING tiles fit no better than validation. Pooled recall @0.70 by birds/tile, TRAIN (6,331 stratified) vs VAL:
     1: 61.0 vs 61.3 | 2: 49.5 vs 48.5 | 3-5: 41.3 vs 41.5 | 6-10: 34.3 vs 34.9 | 11-20: 28.8 vs 30.1 | 21-50: 23.8 vs 26.5 |
     >50: 15.9 vs 9.1 (val n=6 tiles). @0.40 train 92.5 -> 56.2. => no generalization gap: the model does not fit dense
     flocks even on tiles it trained on. Not "too few dense examples to generalise from".
  0a paste test (300 targets, same-frame chips): near neighbours lower the target's score by only ~0.02-0.04 (median
     0.782 -> 0.726-0.761) and the drop does NOT grow with k (k=2 -0.040 mean, k=40 -0.036); far and background arms flat
     (<= 0.016). Pasted flock birds score ~0.67 median (48% >= 0.70) whether 2 or 40 are pasted, near or far -> a flock
     bird's score is carried by the bird, not its neighbours. Caveat: chips are GT-box crops with a 3px feathered edge,
     which may erode tightly-boxed birds -- k-independence holds regardless, absolute chip score is a lower bound.
  0b unmatched >= 0.5 predictions per 100 GT: singles 2.0, 6-10 3.8, 11-20 5.7, 21-50 4.9, >50 10.2; about half are loose
     GT boxes (IoU 0.05-0.4, e.g. large rays/sharks). Contact sheet: the rest is a mix of faint flock specks and empty water
     -- missing labels exist but are a few % of birds, not a dominant signal in val labels.
  Reading so far: H3 (neighbour-context suppression) is minor; H1 as "generalisation from too few dense tiles" is ruled
  out by 0d; what remains is the model underfitting flock birds themselves (appearance/label ambiguity, capacity, or too
  little loss weight on them). Phase 1's dense/weighted arms now test "more gradient on flock birds" rather than
  "more dense examples to generalise from".

## 52493454 — 2026-11-23 — submit_dense_flock_finetune.sh array 0-9%4 (hpg-b200, 1 GPU, 16 CPU, 8h each) — SUBMITTED
Why: Ben's core question -- if training is matched to dense flocks, does dense-flock recall improve? Dense-flock Phase 1,
scripts/dense_flock_finetune.py. Fine-tunes c6ecec12/epoch27 with identical optimisation (15,201 tiles/epoch x 8 epochs,
batch 64, SGD lr 1e-4 constant, USGS_backbone augmentations, no in-loop validation, final epoch kept -- no
val_cls selection, which would pick a different epoch per arm). Task 0 = no fine-tune reference; 1-9 = 3 seeds each of:
  random   15,201 random train tiles (natural ~10% empties) -- the CONTROL (fine-tuning alone shifts calibration)
  dense    all 13,681 train tiles with >= 6 birds + 1,520 empties (10%)
  weighted all train tiles, WeightedRandomSampler weight min(birds, 20), empties held at 10%
Each scored on the full VALIDATION set by density stratum (scripts/density_strata.py; @0.40/@0.70 and at matched overall
precision 0.978), plus the NON-TRAINING remainder of Feb 2022 cap-probe frames (55) and flock_dataset test (36) via
predict_tile 1000/0 -- validation-like (same flights), NOT zero-shot.
Read: dense/weighted vs random at matched precision, per stratum, with the single-bird stratum as the cost.
Outputs: /blue/ewhite/b.weinstein/BOEM/dense_flock/phase1/

## 52491503 + 52493454 — 2026-11-23 — dense-flock Phase 0 (0c) and Phase 1 results — CHECKED
Result (52491503), COMPLETED 43m57s, exit 0:0. 0c VALIDATION recall at equal OVERALL precision (interpolated between
  0.05-grid thresholds -- the grid alone mis-buckets native1000 at 97.79% vs target 97.8%), c6ecec12, no retraining:
    prec 0.970   all   1    3-5  11-20 21-50 >50      prec 0.978   all   1    11-20 21-50
    base800      55.4 70.0 52.9 39.0  34.8  14.5      base800      46.6 62.2 31.0  27.3
    native1000   62.4 77.4 61.0 44.2  41.3  18.6      native1000   52.5 69.5 34.2  29.8
    up1200       66.7 81.5 66.6 49.2  44.5  16.7      up1200       57.5 74.4 38.6  34.0
    nms020       52.9 67.7 50.1 36.8  32.6  13.7      (NMS 0.2 is worse everywhere)
  Resolution is a real lever (+11 pts overall at 1200px, inference only), relatively larger in flocks (21-50: +28% rel
  vs singles +16%) but it does not close the density gap. Precision here is on GT tiles; empty-tile FP and zero-shot
  not checked yet -- needed before any production change (1200px also costs ~2.25x pixels).
Result (52493454), tasks 0-7 COMPLETED (10-38 min each), 8-9 (weighted s1, s2) still RUNNING. VALIDATION recall at
  overall precision 0.97, interpolated, mean of 3 seeds (sd <= 0.007):
              all   1     3-5   6-10  11-20 21-50 >50
    none      55.4  70.0  52.9  45.1  39.0  34.8  14.5
    random    46.6  61.4  42.9  36.3  32.2  27.2  10.0   <- control
    dense     46.9  60.1  44.2  37.8  34.4  29.3   8.7
    weighted  45.8  60.4  42.1  36.0  32.6  25.5   7.2   (seed 0 only)
  (1) Fine-tuning itself hurts: every arm, the random control included, loses ~9 pts vs no fine-tune (8 epochs, SGD lr
  1e-4, 6% subset -- an optimisation artifact, so compare arms only against random). (2) dense vs random: +1.5 to +2.2
  pts at 6-50 birds/tile (5-7x the seed sd -> real), -1.3 on singles. (3) weighted ~= random. Density-matched training
  gives a small real flock gain, an order smaller than the 35-pt density gap and smaller than the resolution effect.
  feb2022 non-training frames (55 frames, 514 real birds, VALIDATION-like): dense 38.5-40.3 vs random 34.8-37.0 vs none
  34.0 recall @0.70 at ~equal precision (87-88%) -- same direction. flock_test numbers are INVALID: its non-training
  frames are 1,675 FalsePositive rows + 79 birds; scoring treated rejected boxes as GT. Script now drops FalsePositive
  rows and no longer scores flock_test.
Cross-check (boem-9c's 52490803, /blue/ewhite/b.weinstein/BOEM/high_loss_tiles/tile_losses.csv): median per-tile focal
  classification loss (torchvision normalises by positive anchors) rises with birds/tile and TRAIN ~= VAL:
    1: 0.050/0.051  3-5: 0.089/0.090  11-20: 0.135/0.113  21-50: 0.168/0.139  >50: 0.200/0.255 (val n=6)
  box regression likewise 0.118 -> 0.363 (train). Independent confirmation of 0d: the model underfits flock birds on
  its own training tiles.
Overall (provisional): underfitting is established (0d + loss); training distribution looks like a minor factor, but
  Phase 1 cannot settle that -- the fine-tune recipe (constant lr 1e-4, last epoch, from a converged checkpoint) cost
  ~9 pts (equal precision 0.97) / ~14 pts (grid read at 0.978) before sampling acted, so the +2 dense gain sits on a
  degraded model (point raised by boem-d5). A gentler recipe (lr 1e-5 or decay) or density sampling in a full training
  run is needed before ruling it out. Resolution is worth ~10 pts with no retraining. Passed to the architecture chat (boem-d5, branch detector-architecture-comparison) as the dense-flock test.
Next: (a) empty-tile FP + zero-shot check for 1000/1200px inference; (b) train at native resolution (min_size 1000-1200)
  -- one full run, the biggest lever found; (c) double-annotated dense tiles to measure the human ceiling (Ben to OK).

## 52502097 — 2026-11-23 — submit_detection_input1000.sh (hpg-b200, 1 GPU, 16 CPU, 120GB, 48h), branch detector-architecture-comparison @f261aad
Why: Ben: train a detector whose train and eval scale match at native 1000 px. torchvision RetinaNet's default
min_size 800 / max_size 1333 shrinks every 1000 px tile to 0.8x in training AND prediction (c6ecec12 included). Dense-flock 0c
(52491503) showed inference-only 1000 px lifts c6ecec12 VALIDATION recall 55.4 -> 62.4 at equal precision 0.97. This is
c6ecec12's recipe exactly (deepforest-bird init, batch 64, lr 0.001, ReduceLROnPlateau, early stop 5, 30 epochs,
same augs) with the one change --input-size 1000. It reads c6ecec12's own split files as-is (--train-csv
train_max_empty_0_10.csv, --val-csv test_max_empty_0_25.csv), because re-running the resample would have drawn a
different empty sample (set-order hashing) and overwritten them. Production venv (DeepForest friendly-beaver), run from the
worktree. The checkpoint records input_size=1000, and detection.load() re-applies it; eval_detection_checkpoint.py and
threshold_sweep.py go through detection.load.
Next: expect ~30-35 min/epoch (GPU-bound at 1.56x pixels, vs 22 min at 800), so ~16 h for 30 epochs; check epoch time and that the
first epochs don't OOM at batch 64. Then score min-val_cls epoch vs c6ecec12 (predicted at 1000 and at 800) with
eval_detection_checkpoint.py (VALIDATION, pooled) + density_strata.py at interpolated equal precision, and on
dense_flock/phase0/0d_train_sample.csv (fit on its own training tiles). val_cls is NOT comparable across scales; select within run only.
Result: PENDING

## 52502538 — 2026-11-23 — submit_zero_shot_input_size.sh (hpg-b200, 1 GPU, 8 CPU, 4h), branch detector-architecture-comparison @8c536b2
Why: Ben: input size may be another recall/precision trade-off axis, so run the zero-shot check. Production c6ecec12/epoch27,
inference only, swept by threshold_sweep.py (new --input-size override) on the pinned holdout (JPG_20260202_141900 +
JPG_20260201_134000, IoU 0.4, 2000-frame seeded unscreened queue sample) at 800 (must reproduce 52121265: 59.0 / 85.4 /
96.2 / 1.5 @0.70), 1000 (native) and 1200 (upsampled). Validation side (dense-flock 0c): 55.4 / 62.4 / 66.7 recall at
equal precision 0.97; empty-val-tile FP rate @0.60 0.05 / 0.14 / 0.22%.
Next: ZERO-SHOT box recall/precision and queue boxes per 1k frames at 0.60 and 0.70, and at matched precision, per size.
Labelled separately from validation. Outputs: /blue/ewhite/b.weinstein/BOEM/zero_shot_input_size/.
Result: PENDING

## 52502655 — 2026-11-23 — submit_dense_flock_input_size.sh c6ecec12/epoch27 (hpg-b200, 1 GPU, 16 CPU, 12h) — SUBMITTED
Why: Ben OK'd checking what 1000/1200 px inference costs outside validation before any production change. 0c showed
predicting at 1000 / 1200 instead of torchvision's 800 adds +7 / +11 pts VALIDATION recall at equal precision 0.97, with
empty-val-tile FP 0.05% -> 0.14% -> 0.22% @0.60 (val empties capped at 25%, no July foam).
scripts/dense_flock_input_size.py (branch dense-flock-diagnostics, run from worktree .claude/worktrees/dense-flock) wraps
detection.load to set transform min_size (max_size scaled from 1333) and reuses unchanged:
  ZERO-SHOT  threshold_sweep.py on the pinned holdout, same args as 52121265 (800 should reproduce 59.0/85.4 @0.70)
  July load  review_load_by_threshold.py's 5,000-frame sample (seed 0) via generate_pool_predictions + human_review
             (800 should reproduce 52348607's c6ecec12 row: 0.60 -> 17 frames / 20 boxes in sample)
Outputs: /blue/ewhite/b.weinstein/BOEM/dense_flock/input_size/ (earlier 52121265 / 52348607 files untouched).
Not a duplicate of boem-d5's 52502097 (TRAINS at 1000); this is inference-only on c6ecec12.
Next: zero-shot recall/precision and reviewer frames at 0.60 by input size -> decide whether to propose 1000/1200 inference.

## 52503248 — 2026-11-23 — submit_arch_smoke.sh (hpg-b200, 1 GPU, 16 CPU, 3h), branch detector-architecture-comparison @e2e59b0
Why: [architecture comparison, Phase 0] plumbing smoke for the DINOv3 / DETR arms before any real training. In the worktree's
DeepForest PR #1473 venv (ac213f01), USGS_backbone.py --smoke 512 (512 random tiles per train/val/zero-shot split, 1 epoch,
scratch dir, Comet tag "smoke"), native 1000 px input, sequentially: (1) R50 RetinaNet, production recipe (bs 64, lr 1e-3),
the training path's version-drift check; (2) RetinaNet + DINOv3 ViT-L/16 sat493m unfrozen, E007 recipe (SGD lr 0.01 @ bs 16,
cosine, bf16-mixed, clip 1.0); (3) Deformable DETR, COCO init (AdamW 1e-4, wd 1e-4, cosine, clip 0.1, bs 16).
Next: each arm "exit 0" with a checkpoint; bf16 validation does not crash (old .numpy() bug); it/s and peak GPU memory
(arch_smoke_<id>_gpumem.csv) -> batch size and epoch-time estimate for Phase 1. Numbers from 512 tiles are not results.
Result (52503248), checked 2026-11-23: COMPLETED 6m37s, exit 0:0. All three arms built at input 1000/1000, trained 1 epoch,
  validated, ran pre/post zero-shot validate and saved checkpoints; bf16-mixed validation did NOT crash (DINOv3 arm).
  DINOv3 319M params all trainable (unfrozen as intended). Smoke metrics (recall 0 after 32 steps) are meaningless, as expected.
  Throughput (single short epoch incl. warm-up, 16 loader workers, so rough) and peak GPU memory on 1 B200:
    R50 RetinaNet   bs 64  1.71 it/s ~109 img/s   66.6 GB
    DINOv3 ViT-L    bs 16  1.70 it/s  ~27 img/s   90.6 GB
    Deformable DETR bs 16  1.44 it/s  ~23 img/s   88.3 GB
  => on the 240,635-tile train file: DINOv3 ~2.5 h/epoch, DETR ~2.9 h/epoch per GPU (R50 ~37 min at 1000 px).
  30 epochs on 1 GPU would be ~75-87 h, so Phase 1 needs multi-GPU and/or fewer epochs (Ben to choose budget).
Next: decide GPUs x epochs for Phase 1; bs 32 likely fits for DINOv3/DETR (~90 GB at 16 of ~180 GB).

## (no job) — 2026-11-23 — H-CAST promotion: 52121226 wired into production
Why: Ben: promote 52121226 -- it covers 5 more flat classes at no real accuracy tradeoff (77.37 vs 77.56 Species@1 on
  different val sets; no fair head-to-head was run).
Changes: built output/usgs_hier/run_52121226/species.csv with build_hcast_label_csv.py off the 0139af8c split (72 rows,
  51 genus / 21 family). hierarchical.yaml checkpoint + label_csv now point INTO run_52121226/ (md5 9d4a9821...) rather
  than overwriting output/usgs_hier/best_checkpoint.pth, so the previous 40306075 files stay intact for running jobs and
  rollback is two config lines.
Verified: Hydra compose + load_hcast_model on CPU, heads 72/51/21, forward (B,72)/(B,51)/(B,21), species_71 =
  Chelonioidea sp. Flat 0139af8c val classes H-CAST cannot name: only Columba livia (absent from taxonomy.json).
  Not run: end-to-end pipeline on a flight. Main run path re-runs classification + H-CAST every run (.prediction_cache
  only narrows the image pool), so it picks the new checkpoint up with no cache work.
  Separate, unrelated to this promotion: upload_full_flight never re-predicts on a stale cache stamp and doesn't stamp
  H-CAST, so full-flight uploads after a classifier change carry human annotations only. Moved to its own branch
  full-flight-cache-repredict (276510e) + issue weecology/BOEM#35, not on this branch. Edge case (rarely used path).
Next: score both checkpoints on the 1,612 new-val boxes neither trained on, for the record.

## 52505453 — 2026-11-23 — submit_arch_overfit.sh (hpg-b200, 1 GPU, 16 CPU, 3h), branch detector-architecture-comparison @83b1414
Why: [architecture comparison, Phase 0] learning check before Phase 1 (Ben chose 2xB200 x 15 epochs per arm). In smoke
52503248 DETR's val_loss_ce went 0.90 -> 702 after one 32-step epoch (cardinality error 0.05 -> 232), which is either the
mostly-empty smoke val set or a broken setup. Each arm trains AND validates on the same 256 bird tiles (685 boxes,
/blue/ewhite/b.weinstein/BOEM/architecture_comparison/overfit/overfit_256.csv, seed 0 from train_max_empty_0_10.csv)
for 30 epochs at 1000 px, Phase 1 recipes: R50 (positive control, bs 16, lr 1e-3), DINOv3 (SGD 0.01 cosine bf16 clip 1),
Deformable DETR (AdamW 1e-4 wd 1e-4 cosine clip 0.1, monitor val_loss). Checkpoints top-1 only, in overfit/checkpoints/.
Next: map / box_recall on the fitted tiles rising for every arm (R50 should be near-perfect). An arm that stays near 0 gets
fixed before Phase 1. These are fit numbers on training tiles, not validation.
Result (52505453), checked 2026-11-23: COMPLETED 25m54s, exit 0:0 overall, but the DINOv3 arm exited 1. FIT on its own 256
  tiles (DeepForest validate(), score_thresh 0.4; training-tile fit, not validation), before -> after 30 epochs:
    R50 RetinaNet    box_recall 0.317 -> 0.882, box_prec 0.949 -> 0.942, map_50 0.233 -> 0.633
    Deformable DETR  box_recall 0.015 -> 0.806, box_prec 0.000 -> 0.919, map_50 0.004 -> 0.630   => DETR learns; setup OK
    DINOv3           CRASHED at the epoch-5 ImagesCallback: no predictions >= 0.4 yet after 80 steps -> empty DataFrame
                     with no image_path (DeepForest callbacks.py _log_last_predictions bug). Not evidence it can't learn.
  Fixed in USGS_backbone.py (SafeImagesCallback skips such epochs). Phase 1 task 0 (52507234_0) had already started on the
  old code, but on full data it should predict >= 0.4 long before its epoch-5 callback; DINOv3-only overfit rerun below.

## 52507234 — 2026-11-23 — submit_arch_phase1.sh array 0-1 (hpg-b200, 2 GPU DDP each, 12 CPU/task, 240GB, 36h), branch detector-architecture-comparison @f9c3e71
Why: [architecture comparison, Phase 1] Ben: 2 B200 per arm, 15 epochs; submitted before the overfit check 52505453
finished, at Ben's request. Task 0 = RetinaNet + DINOv3 ViT-L/16 sat493m unfrozen (SGD lr 0.02 @ batch 32, cosine 15 ep,
bf16-mixed, clip 1.0); task 1 = Deformable DETR COCO init (AdamW 1e-4, wd 1e-4, cosine, clip 0.1, monitor val_loss).
Both: c6ecec12's train_max_empty_0_10.csv / test_max_empty_0_25.csv read as-is, same augmentations, native 1000 px input,
batch 16/GPU, no early stopping, every epoch checkpointed under training/checkpoints/<comet id>/. Smoke 52503248 put
DINOv3 at ~27 img/s and DETR at ~23 img/s per GPU -> ~20 h each.
Next: if 52505453 shows an arm not learning on its own training tiles, cancel that task. Otherwise pick the best epoch by
the monitored val loss, then VALIDATION (eval_detection_checkpoint.py, pooled), ZERO-SHOT (threshold_sweep.py) and
density_strata.py on val + dense_flock/phase0/0d_train_sample.csv, against c6ecec12 (at 1000 px, the dense-flock chat's
0c numbers) at interpolated equal precision. Labelled separately.
Result (52507234), checked 2026-11-23: CANCELLED by me after ~35 min, both tasks deadlocked. On each, rank 1 raised
  "DataLoader within local rank has zero length" in USGS_backbone.py _log_prediction_images (pre-training zero-shot Comet images):
  main.predict_image on ONE image through the 2-GPU DDP trainer leaves rank 1 empty; rank 0 then hung. Never hit before because
  production trains on 1 GPU. Fixed (image logging skipped when devices > 1); relaunched behind a 2-GPU smoke, below.

## 52509099 — 2026-11-23 — ARMS=retinanet_dinov3 submit_arch_overfit.sh (hpg-b200, 1 GPU, 3h), branch detector-architecture-comparison @876d217
Why: rerun of 52505453's DINOv3 arm with the ImagesCallback crash fixed: does DINOv3 fit its own 256 training tiles?
Next: if box_recall/map_50 stay near 0 after 30 epochs, cancel 52507234_0 (Phase 1 DINOv3) and debug lr/init first.
Result (52509099), checked 2026-11-23: python exit 0 (sacct FAILED 1:0 is only the script's last false [[ ]] test). DINOv3 fit
  on its own 256 tiles after 30 epochs (480 steps): box_recall 0.000 -> 0.172, box_prec 0.556, map_50 0.023, val_cls 1.150 -> 0.448.
  Learning but slow vs R50 0.882 / DETR 0.806 recall: only DINOv3's encoder is pretrained (FPN + head random), while R50 starts
  from the full deepforest-bird detector and DETR from a full COCO detector. Not grounds to drop the arm; Phase 1 has ~112k steps.

## 52511271 -> 52511275 — 2026-11-23 — submit_arch_phase1.sh: 2-GPU smoke (SMOKE=512, 3 ep) then Phase 1 relaunch (afterok), branch detector-architecture-comparison @3dae124
Why: relaunch of cancelled 52507234 (same arms, recipe and data: DINOv3 sat493m / Deformable DETR, 2xB200, 15 ep, 1000 px)
after the DDP image-logging fix. 52511271 runs both arms in the identical 2-GPU DDP layout on 512 tiles per split for 3 epochs, so
pre/post zero-shot validate, the every-3rd-epoch box metrics and checkpointing are all exercised on 2 ranks. 52511275 starts only
if both smoke tasks exit 0.
Next: if 52511271 fails, 52511275 never starts (DependencyNeverSatisfied) -- read arch_p1_52511271_{0,1}.err. Otherwise as 52507234's Next.
Result (52511271 smoke), checked 2026-11-23: both tasks COMPLETED exit 0:0 (3m07s DINOv3, 2m29s DETR). On 2 DDP ranks:
  pre-training zero-shot validate, 3 training epochs (16 steps each), post-training validation + zero-shot, checkpoints; Comet
  prediction images skipped as intended. 52511275 released (PENDING, Priority).
Update (52511275), 2026-11-23 22:40: both RUNNING, GPUs 63-100% util. Lightning's progress bar writes nothing to the .out
  during an epoch -- watch checkpoint mtimes instead. Comet/ckpt dirs: DINOv3 = training/checkpoints/6fc49164bfa548d984f3af18f8352f2a
  (2.55 GB/ckpt incl. optimizer state), DETR = training/checkpoints/5b01a721da604e5da5177ae248f61d20 (0.48 GB).
    DINOv3 epoch00 20:29 val_cls 0.1205, epoch01 21:50 val_cls 0.0973 -> ~81 min/epoch -> 15 ep end ~15:30 11-24
    DETR   epoch00 20:52 val_loss 0.651, epoch01 22:29 val_loss 0.587  -> ~97 min/epoch -> 15 ep end ~19:30 11-24 (36 h limit OK)
  (1000 px R50 52502097 is at val_cls 0.1136 at epoch01; val_cls is not comparable across architectures/scales -- context only.)
  Empty dirs training/checkpoints/52511275 and /52512566 are the non-zero-rank _run_id fallback (only rank 0 writes); harmless.
Result (52511275_0, DINOv3), checked 2026-11-24 16:35: COMPLETED 20h26m, exit 0:0, clean .err. 15 epochs, ~81 min each.
  val_cls by epoch: 0.1205 0.0973 0.0902 0.0860 0.0916 0.0876 0.0829 0.0891 0.0861 0.0914 0.0846 0.0853 0.0849 0.0845 0.0847.
  Min = epoch06 (0.0829), mid-cosine; epochs 10-14 flat ~0.0846. Checkpoint records input_size 1000. The log's post-training
  zero-shot validate() "box recall 0.853 / precision 0.793" is DeepForest's per-tile mean -- NOT pooled box recall, not quoted.
  Scoring epoch06 and epoch14 below. 52511275_1 (DETR) still running.
Result (52511275_1, Deformable DETR), checked 2026-11-24 20:40: COMPLETED 1d00h34m, exit 0:0, clean .err. 15 epochs ~97 min.
  val_loss 0.651 0.587 0.572 0.606 0.549 0.515 0.498 0.473 0.442 0.460 0.428 0.434 0.405 0.413 0.406; min epoch12 (0.4053), flat to e14.
  Checkpoints training/checkpoints/5b01a721da604e5da5177ae248f61d20/. Scoring epoch12: job 52679158.

##  52645770(dinov3_e06) 52645776(dinov3_e14) — 2026-11-24 — submit_score_detector.sh, DINOv3 Phase 1 epoch06 (min val_cls) and epoch14 (final), branch detector-architecture-comparison @30ba9be
Why: [architecture comparison] score the DINOv3 RetinaNet (6fc49164) against c6ecec12. Per checkpoint, at its recorded
1000 px input: VALIDATION pooled recall/precision (eval_detection_checkpoint.py, test_max_empty_0_25.csv); density strata at
equal precision 0.97; training-tile fit on dense_flock/phase0/0d_train_sample.csv; ZERO-SHOT threshold_sweep.py
(pinned holdout + 2000-frame queue). Outputs: /blue/ewhite/b.weinstein/BOEM/architecture_comparison/scores/<label>/.
Next: compare with c6ecec12 at 800 (52344877 / 52121265) and at 1000 inference-only (dense-flock 0c, 52502538), and with the
1000 px R50 retrain 52502097 once the dense-flock chat scores it -- that is the same-scale, same-data reference.
Validation and zero-shot reported separately, size-binned.
Result (52645770, dinov3_e06), checked 2026-11-24: FAILED 23m, exit 1 at step 2 -- density_strata.py report() KeyError 'tp'
  (matched_precision rows had no tp column; same bug upstream on dense-flock-diagnostics). Step 1 OK at input (1000,)/1000.
  VALIDATION pooled box recall / precision (IoU 0.4): 0.40 87.2/92.3  0.50 79.6/95.1  0.60 67.2/96.9  0.70 49.0/98.2  0.80 30.8/99.3.
  [c6ecec12@800, 52344877: 0.40 84.0/92.0  0.60 61.6/96.4  0.70 45.7/97.9]. Scorer fixed @4b3ae1e; steps 2-4 rerun as 52679157 (SKIP_VAL=1).
  52645776 (e14) still pending; picks up the fixed scorer at runtime.
Result (52645776 e14, 52679157 e06 steps 2-4), checked 2026-11-25: both COMPLETED exit 0:0; every predict step logged input
  (1000,)/1000. Outputs architecture_comparison/scores/dinov3_e{06,14}/. Interpolated, one seed:
  ZERO-SHOT recall at matched precision 80 / 85.4 / 90%:  c6ecec12@800 62.7 / 59.0 / 52.9 (ceiling 70.0)
    c6ecec12@1000 61.3 / 56.4 / 47.0   R50 retrain@1000 e0cb9f95 60.4 / 55.6 / 48.0   DINOv3 e06 62.8 / 57.5 / 50.7 (71.0)
    DINOv3 e14 63.3 / 57.5 / 50.4 (71.4). => beats same-scale R50 by ~+2 but does NOT clear the production gate (59.0 @85.4%).
    Unpaired; no bootstrap yet.
  VALIDATION @ precision 0.97, all / 11-20 / 21-50: R50@1000 62.3 / 43.2 / 37.7; c6ecec12@1000 62.4 / 44.2 / 41.3;
    DINOv3 e06 66.5 / 53.4 / 43.8; e14 66.0 / 51.3 / 41.9.
  TRAINING-tile fit (0d sample) @ precision 0.97, all / 11-20 / 21-50: R50@1000 17.2 / 22.1 / 16.0; c6ecec12@1000 19.2 / 22.8 / 18.0;
    DINOv3 e06 21.5 / 25.3 / 21.3; e14 22.5 / 27.3 / 22.8 -> DINOv3 fits its own flock tiles better at equal precision
    (at a fixed 0.70 it is LOWER, 30.9 vs 34.8 at 11-20: its scores sit lower, so fixed thresholds are not comparable).
Result (52679158 DETR e12): FAILED in 50 s -- eval_detection_checkpoint.py printed m.model.score_thresh, which the DETR wrapper
  lacks. Logging fixed; rescoring as 52695755.

## 52696169 — 2026-11-25 — submit_dinov3_size_sweep.sh array 0-1 (800, 1200; hpg-b200, 1 GPU, 16 CPU, 10h), branch detector-architecture-comparison @ebf1310
Why: [architecture comparison] paired zero-shot bootstrap (dense-flock chat): DINOv3 e14@1000 beats same-scale R50@1000 at every
precision (+2.0 [+0.6,+3.5] at 85.4%), ties production c6ecec12@800 at 80% / 85.4% (-1.2 [-2.9,+0.3]) and loses at 90%
(-2.8 [-4.8,-1.3]). Every model loses zero-shot going 800 -> 1000, increasingly at high precision, so predict DINOv3 (trained at
1000) at 800 (production 800/1333) and 1200. Uses the dense-flock input_size_sweep.py (37732b5) from this worktree: validation
strata, zero-shot sweep, July review load (production gates 0.60), cost. Outputs dense_flock/size_sweep/dinov3_e14/in{800,1200}/.
Next: `input_size_sweep.py aggregate dinov3_e14` + paired bootstrap vs c6ecec12@800; gate = beat 59.0 at 85.4% (paired CI > 0).
Result (52696169_0/_1), checked 2026-11-25: both FAILED exit 1 at the July step: CropModel.forward() got an unexpected
  keyword argument 'metadata' -- the pipeline's classifier call needs friendly-beaver CropModel (PR #1334), absent from this
  worktree's PR #1473 venv (the load-only CPU check passed; prediction does not). Validation predictions and the zero-shot sweep
  finished at the right sizes (logged 800/1333 and 1200/1200). No July review load for DINOv3 until #1473 + #1334 share a ref.
  ZERO-SHOT paired frame bootstrap vs c6ecec12@800 (input_size_sweep.py paired, 904a975), recall diff at precision 80/85.4/90%:
    DINOv3 e14@800   -0.5 [-1.7,+0.6] / -1.7 [-3.5,-0.1] / -3.4 [-5.4,-1.6]
    DINOv3 e14@1000  +0.7 [-1.0,+2.4] / -1.2 [-2.9,+0.3] / -2.8 [-4.8,-1.3]
    DINOv3 e14@1200  +1.2 [-0.4,+2.9] / -3.5 [-5.4,-1.6] / -9.3 [-11.9,-7.2]
  => DINOv3 does not clear the production zero-shot gate at any input size; best at its training size (1000).


## 52755339 — 2026-11-25 — threshold_sweep.py DETR epoch12 zero-shot only (sbatch --wrap, hpg-b200, 1 GPU, 4h), branch detector-architecture-comparison
Why: 52695755 (DETR e12 scoring) finished validation, strata and 0d train fit, then FAILED in the zero-shot step on my own
logging line (threshold_sweep.py printed m.model.transform; the DETR wrapper has none). Fixed (detection.input_size); this
reruns only step 4. Outputs architecture_comparison/scores/detr_e12/threshold_sweep_detr_e12.json.
Next: paired bootstrap vs c6ecec12@800 and vs e0cb9f95@1000; DETR's validation / train-fit tables are already in detr_e12/.
Result: PENDING

## 53559406 — 2026-11-30 — slurm/submit_scale_probe.sh array 0-16 (hpg-b200, 1 GPU each, 6h), branch detector-architecture-comparison @9603a87
Why: [scale robustness S0, docs/scale_robustness_plan.md] DETR's zero-shot gap is low scores on >128 px birds (21% of Gulf
zero-shot GT, 1.4% of training). Ben 2026-11-30: IoU 0.3 is now the primary detection metric (0.4 alongside); probe with
inference only before any augmentation training. Tasks: 0-3 zoom probe (3,000 validation tiles, seed 0, shown 1/1.5/2/3x
larger) for R50 prod c6ecec12, R50@1000 e0cb9f95, DINOv3 e14, DETR e12; 4-12 zero-shot with 1250/1500/2000 px patches resized to
1000 (0.8/0.67/0.5x) for c6ecec12, DINOv3 e14, DETR e12; 13-16 DETR zero-shot at epochs 03/06/09/14. Zero-shot at --iou 0.3,
queue sample 500. Outputs /blue/ewhite/b.weinstein/BOEM/architecture_comparison/scale_probe/{zoom,downscale,detr_epochs}/.
Next: `zoom_probe.py --score scale_probe/zoom/*`; rescore downscale/epochs at matched precision 85.4/90% by GT size, IoU 0.3 and
0.4, paired frame bootstrap vs c6ecec12@800. Decide whether a downscale beats production and whether S1 augmentation runs are needed.
Result (53559406), checked 2026-12-01: all 17 tasks COMPLETED exit 0:0 (8-32 min). Scored on CPU in-session:
  zoom_probe.py --score -> scale_probe/zoom/zoom_probe_summary.csv; detr-recipe-ablation scripts/size_taxon_recall.py (500-frame
  paired bootstrap vs c6ecec12@800 p1000) -> scale_probe/{downscale,detr_epochs}_summary_p{0.854,0.90}.{csv,txt}. ZERO-SHOT at 85.4%:
  S0a ZOOM (VALIDATION tiles, IoU 0.3, precision 0.95; recall at 1/1.5/2/3x, retention at 2x): R50 prod .660/.754/.641/.277 (0.97),
    R50@1000 .738/.760/.598/.266 (0.81), DINOv3 e14 .834/.776/.629/.258 (0.75), DETR e12 .856/.683/.431/.117 (0.50). DETR is the
    most scale-fragile: shown 2x larger, its native 32-64 px birds fall .86->.34 and 64-128 .83->.28 (R50 prod .82->.62, .88->.76).
    So DETR's size problem is not only dolphins; enlarged birds also collapse. Caveat: upsampled = blurrier, not truly larger.
  S0b DOWNSCALE (ZERO-SHOT, 85.4%, IoU 0.3 / 0.4, vs R50 prod p1000 69.7 / 58.9): no arm beats production beyond the CI. R50 p1250
    71.0 (+1.2 [-0.6,+3.0]) / 61.4 (+2.5 [-0.2,+6.1]); p2000 costs rays -18 at IoU 0.3. DINOv3 p2000 71.0 (+1.3 [-1.5,+4.5]).
    DETR p1250 vs its own p1000: 65.8 vs 63.4 (IoU 0.3), 57.9 vs 47.0 (IoU 0.4, mostly better box fit on 32-128 px birds),
    but dolphins stay 0.6-8% and rays 0-3% at every downscale; >128 px only 30 -> 37 at p2000. Same picture at 90% precision.
  S0c DETR PER EPOCH (ZERO-SHOT, 85.4%, IoU 0.3): all 59.7/62.4/65.9/63.4/63.8 at e03/06/09/12/14; >128 px 24.9/34.6/35.8/30.0/29.6;
    dolphins 2.4/7.7/8.3/1.2/0.6. The marine hole exists from epoch 3; it is not overfitting caused by val_loss selection. e09 is best
    overall (-3.8 [-7.4,+0.5] vs R50 prod) and has a slight large-box peak, so val_loss picking e12 costs ~2.5 pts.
Conclusions: (1) keep production at patch 1000 / input 800; no downscale clears the CI. (2) Shrinking the input does not fix DETR's
  dolphins/rays, so the marine gap is not just apparent size. It points at the recipe/supervision (ablation 53583438 running) and
  taxon rarity. (3) S1 augmentation is justified for DETR (half its recall lost at 2x zoom) but low priority for R50 prod (0.97 retention).
Next: wait for the DETR recipe ablation; if no recipe arm fixes the marine animals, run S1-3 (oversample >64 px tiles) on DETR before S1-1/S1-2.
Result (53559406, checked 2026-12-01): all 17 tasks COMPLETED exit 0, no Traceback. Zoom probe (tasks 0-3) ran 1/1.5/2/3x
  on 3,000 val tiles (2x: 4,594 boxes; 3x: 4,580); predictions written, NOT YET SCORED (zoom_probe.py --score still to run).
  Zero-shot (648 frames, 1,229 GT, 2 Gulf flights, IoU 0.3), best recall at precision >=85.4% / >=90% on the 0.05 threshold grid:
    downscale  r50_prod c6ecec12: p1250 71.2/66.6  p1500 70.8/67.5  p2000 69.4/64.8
               dinov3_e14:        p1250 69.4/66.0  p1500 70.2/64.4  p2000 70.8/68.2
               detr_e12:          p1250 66.2/61.6  p1500 63.4/61.2  p2000 64.9/62.6
    DETR epochs (native): e03 60.5/56.1  e06 60.9/56.5  e09 66.8/62.2  e14 63.2/60.4 (e09 best; later epochs lose recall)
  80% recall is unreachable for every model except DETR e09/e14 (80.1-80.8% at thr 0.10, 11.6-14.2 FP/img).
  CAVEAT: there is no native-1000 px sweep at IoU 0.3 for any model (the existing scores/* sweeps are IoU 0.4: dinov3_e14 56.1,
  detr_e12 44.2 @P85.4), so these numbers do NOT yet say whether downscaling helps. The ranking R50 >= DINOv3 > DETR holds at every
  downscale.
Next: run a native (p1000) IoU 0.3 sweep for c6ecec12/dinov3_e14/detr_e12 as the baseline; score the zoom probe; break recall down by
  GT size (>128 px) before deciding on S1 augmentation runs.

## 53568334 — 2026-11-30 — slurm/submit_r50_general_init.sh SMOKE=256 array 0-1 (hpg-b200, 1 GPU, 1h), branch detector-architecture-comparison @c846247
Why: [architecture comparison, backbone-init control] Ben: production R50 and the R50@1000 retrain e0cb9f95 both start from
weecology/deepforest-bird (a general bird detector), while DINOv3 starts from sat493m and DETR from COCO, so "nothing beats
production" may be bird pretraining, not architecture. New arm: e0cb9f95's recipe exactly (batch 64, lr 0.001, ReduceLROnPlateau,
early stop 5, 30 ep, native 1000 px, c6ecec12's split files as-is, same augs) with only the init changed:
task 0 = COCO_V1 ResNet-50+FPN, fresh heads (DeepForest default); task 1 = ImageNet ResNet-50 only, random FPN+heads.
CPU check: same RetinaNetHub, anchors and 11 frozen stem/layer1 params as the bird init; weights differ as intended.
Worktree venv (DeepForest main + #1473), not the friendly-beaver venv e0cb9f95 used -- a minor second variable.
This is the 256-tile, 3-epoch smoke run; it confirms the plumbing and that detection.load reloads a model.name=None checkpoint.
Next: if both tasks pass and the checkpoint reloads, submit the full array.
Result (53568334), checked 2026-11-30: both COMPLETED exit 0:0 (2m08s coco, 1m50s imagenet); logged input (1000,1000); train,
  val and zero-shot steps ran (zero-shot recall 0.0 is expected: fresh heads after 3 epochs on 256 tiles score nothing above 0.4).
  Smoke checkpoints sit in node /tmp, so reload was checked locally instead: a model.name=None Lightning checkpoint reloads through
  detection.load with the trained weights (marker bias kept), label Object, input (1000,1000). Full array submitted: 53568896.

## 53568896 — 2026-11-30 — slurm/submit_r50_general_init.sh array 0-1 (hpg-b200, 1 GPU, 16 CPU, 120GB, 48h), branch detector-architecture-comparison @c846247
Why: [architecture comparison, backbone-init control] full runs of the 53568334 arm: R50 RetinaNet with e0cb9f95's recipe at 1000 px,
init = 0 COCO_V1 ResNet-50+FPN / 1 ImageNet ResNet-50 (no deepforest-bird pretraining). Comet names r50_init_{coco,imagenet}_1000.
Next: ~30-35 min/epoch, so <=17 h for 30 epochs (early stop 5). Then score the min val_cls epoch per run with submit_score_detector.sh
(validation pooled + density strata, 0d train fit, zero-shot) at IoU 0.3 (primary) and 0.4, paired frame bootstrap vs e0cb9f95@1000 (the
cost of dropping bird pretraining) and vs DINOv3 e14 / DETR e12 (architecture with no bird pretraining on either side).
Update, 2026-12-01 13:45: both RUNNING, ~46 min/epoch (slower than the 30-35 min guess), no errors. Checkpoints (by start time / epoch timing):
  coco = training/checkpoints/aadbe037be6b4f9082ef84192caae40b, epoch25 done, min val_cls 0.0809 @e24; imagenet = 551908c6189648068a16cdd8a0a2b483,
  epoch24 done, min 0.0818 @e22/e23. Neither early-stopped; 30 epochs end ~17:15 (coco) / ~17:05 (imagenet) today.
  (bird-init e0cb9f95 reference ran the same recipe; val_cls is comparable WITHIN the R50 1000 px family only.)
Result (53568896), checked 2026-12-01 23:40: both COMPLETED exit 0:0, 30 epochs each, no early stop. Min val_cls: coco 0.0806 @e26,
  imagenet 0.0806 @e29 (e26 0.0807). Scoring submitted: 53773395 (r50_coco_e26), 53773396 (r50_imagenet_e29).

## 53579966 (smoke) → 53579967 (full, afterok) — 2026-11-30 — submit_arch_phase1.sh --array=2 (hpg-b200, 2 GPU DDP, 36h), branch detector-architecture-comparison @2950ef5
Why: [architecture comparison, backbone-init 2x2] Ben: put the general bird detector's ResNet-50 into Deformable DETR. HF
SenseTime/deformable-detr uses a timm ResNet-50; all 265 deepforest-bird backbone.body tensors load 1:1 (strict, CPU-verified),
encoder/decoder keep COCO weights, same frozen stem/layer1 as the COCO arm. Recipe identical to 52511275_1 (DETR COCO, 5b01a721):
AdamW 1e-4, wd 1e-4, cosine 15 ep, clip 0.1, batch 16x2, native 1000 px, c6ecec12's split files, monitor val_loss. Fills the
missing cell of {RetinaNet, DETR} x {bird R50, general R50}: e0cb9f95 / 53568896 / 5b01a721 / this.
Smoke = 256 tiles, 3 epochs; full run starts only if it exits 0. Expect ~97 min/epoch -> ~25 h.
Next: score min-val_loss epoch with submit_score_detector.sh; paired frame bootstrap vs DETR-COCO e12 (value of bird pretraining under
the DETR head) and vs e0cb9f95 (head/neck with backbone weights fixed). IoU 0.3 primary, 0.4 alongside; validation and zero-shot
separately, by box size (watch >128 px marine animals, DETR-COCO's zero-shot hole).
Result (53579966 smoke), checked 2026-11-30: COMPLETED 3m23s exit 0:0. Both DDP ranks logged "Loaded deepforest-bird ResNet-50
  body into DeformableDetr: 265 tensors, All keys matched"; input (1000,1000); train/val/zero-shot ran (near-zero recall expected at
  256 tiles x 3 epochs). Full run 53579967 released from the dependency, PENDING (Priority).
Update (53579967), 2026-12-01 13:45: RUNNING 18.5 h, ~98 min/epoch, clean .err. Checkpoints training/checkpoints/77765a6340b9433fa3b94279beceb0c2
  (empty training/checkpoints/53579967 is the non-rank-0 fallback dir). val_loss e00-e10: 0.714 0.586 0.558 0.546 0.522 0.527 0.463 0.487
  0.454 0.431 0.444 -- tracking DETR-COCO 5b01a721 (0.651 0.587 0.572 0.606 0.549 0.515 0.498 0.473 0.442 0.460 0.428) within noise.
  15 epochs end ~20:00 today.
Result (53579967), checked 2026-12-01 23:40: COMPLETED exit 0:0, 15 epochs. val_loss e11-e14 0.418 0.409 0.425 0.406; min @e14 (final).
  Scoring submitted: 53773397 (detr_birdr50_e14).

## 53580170 — 2026-11-30 — slurm/submit_sinr_jitter.sh array 0-3 (hpg-default, 16 CPU, 6h), branch species-geo-priors (worktree)
Why: [geo priors] the BOEM+GBIF SINR encoder (E4a, CPU run in-session, b7b7b73) gives +1-4 box / +2-4 macro as a post-hoc prior,
but its ranges are coast-tight. User wants a coarse "can it occur here at all" prior. Jitter every presence point by
N(0, sigma) degrees, sigma in {0, 1, 2.5, 5}; also sweep a probability floor eps in {0, 1e-3, 1e-2, 0.05, 0.2}, with lam and eps
tuned on the other flight half. sigma=0 reruns geo_priors/sinr/boem_gbif (overwrites the in-session result with the eps sweep added).
Outputs: /blue/ewhite/b.weinstein/BOEM/geo_priors/sinr/boem_gbif{,_j1,_j2.5,_j5}/report.txt
Next: range maps per sigma (royal tern, grey seal, gannet, eider) + an HTML artifact for the user.

## 53583437 (smoke) → 53583438 (train, afterok) → 53583439 (score, aftercorr) → 53583440 (summary, afterany) — 2026-11-30 — DETR recipe ablation, branch detr-recipe-ablation @824d0a1 (worktree .claude/worktrees/detr-recipe-ablation)
Why: [DETR box-size audit] Ben: measure what each Deformable DETR paper-recipe setting buys, without changing defaults. DETR
5b01a721 ties R50/DINOv3 on birds and leads below 32 px, but zero-shot it gets ~0-1% of dolphins and 0% of rays (R50/DINOv3 ~48% / ~30%):
it localises them but scores them 0.1-0.3. The audit found 3 HF defaults that depart from the paper: auxiliary_loss off (only the last
of 6 decoder layers is supervised), class weight 1 (paper 2), no box refinement (sampling offsets do not scale with box size).
RetinaNet also gives a >128 px box ~28 positive anchors vs DETR's 1 Hungarian match (1.1% of training GT is >128 px).
Arms (array 0-4, 2 B200 DDP each, 40 h): 0 base (new seed = noise floor vs 5b01a721), 1 aux (--detr-aux-loss), 2 cls2
(--detr-class-weight 2: class_cost 2, box coefs /2 since HF hard-codes loss_ce=1), 3 refine (SenseTime/deformable-detr-with-box-refine),
4 paper (all three). Everything else = 5b01a721 (AdamW 1e-4 wd 1e-4, cosine 15 ep, clip 0.1, 1000 px, 16x2, val_loss, same CSVs/augs).
transformers 5.9 crashes loading the box-refine weights with 1 class; detection.meta_safe_tie_check works around it (CPU-verified:
loss terms, save, reload with identical weights, predict). Plan: docs/detr_recipe_ablation.md on the branch.
Smoke 53583437 = all 5 arms, 256 tiles, 3 ep; training starts only if all 5 exit 0. Scoring (per arm, best-val_loss epoch AND epoch 14,
since val_loss is not comparable across arms): validation, density strata, 0d train fit, zero-shot sweep ->
/blue/ewhite/b.weinstein/BOEM/architecture_comparison/detr_recipe/scores/detr_recipe_<arm>_<best|last>/. Summary ->
/blue/ewhite/b.weinstein/BOEM/architecture_comparison/detr_recipe/summary_{best,last}.txt (scripts/size_taxon_recall.py: matched
precision zero-shot 85.4% / val 95+97%, IoU 0.3 primary + 0.4, by size bin and taxon, paired frame bootstrap vs base) + min/epoch.
Compute: ~250-300 B200-hours training + 5 x <=12 h 1-GPU scoring.
Next: check smoke (each arm's "DETR recipe:" line shows the intended with_box_refine/auxiliary_loss/class_cost; aux arms log loss_ce_0..4).
On completion: per setting, buys = arm - base on zero-shot dolphins / rays / >128 px / overall (IoU 0.3); costs = arm - base on
validation <16 and 16-32 px + min/epoch. Count an effect only if it clears the bootstrap CI AND the base vs 5b01a721 seed gap.
paper vs the sum of single effects = interaction. If one setting closes the marine gap, re-score it with the scale probe (S0) and
consider it for the DETR arm of the architecture comparison.
Result (53583437 smoke), checked 2026-12-01: all 5 tasks COMPLETED exit 0:0 (2m11-2m14 plain, 3m35-3m37 box-refine), no Traceback.
  "DETR recipe:" lines as intended: base refine F/aux F/class_cost 1; aux aux T; cls2 class_cost 2.0, bbox 2.5, giou 1.0; refine
  with_box_refine T (box-refine weights loaded, no meta-tensor crash); paper refine T + aux T + cls 2.0/2.5/1.0. Aux arms (1, 4) log
  loss_ce_0..4. Train 53583438 released: tasks 0-1 RUNNING, 2-4 PENDING (QOSGrpMemLimit, the group's memory quota; they start as
  memory frees). Score 53583439 / summary 53583440 waiting on dependencies.
Result (53583438 train / 53583439 score / 53583440 summary): PENDING
Result (53580170, checked 2026-11-30): all 4 tasks COMPLETED (42-64 min). Held-out mean box / macro: sigma0 83.4/61.1,
  sigma1 84.2/60.3, sigma2.5 83.5/59.0, sigma5 83.3/58.4 (baseline 80.9/58.2). eps floor never selected. Coarser = less macro gain;
  1 deg best on box. A binary 5 deg range mask (CPU, geo_priors_range_mask.py) is safe but gains ~0. Write-up: SPECIES_GEO_PRIORS_PLAN.md E4b
  (species-geo-priors @ worktree), artifact https://claude.ai/artifact/Nh26k5kHy37wA95iYHWSmu.
Next: held-out-region test (GulfEast) to measure generalization to new locations.

## 53773395 (r50_coco_e26) 53773396 (r50_imagenet_e29) 53773397 (detr_birdr50_e14) — 2026-12-01 — submit_score_detector.sh, branch detector-architecture-comparison @2950ef5
Why: [architecture comparison, backbone-init 2x2] score the min-validation epoch of the three finished init-control runs
(53568896_0 coco aadbe037 e26, 53568896_1 imagenet 551908c6 e29, 53579967 bird-R50 DETR 77765a63 e14). Same 4 steps as
52645770: VALIDATION pooled (test_max_empty_0_25), density strata at precision 0.97, 0d train fit, ZERO-SHOT threshold sweep.
Outputs: /blue/ewhite/b.weinstein/BOEM/architecture_comparison/scores/{r50_coco_e26,r50_imagenet_e29,detr_birdr50_e14}/.
Next: paired frame bootstrap at IoU 0.3 (primary) and 0.4: R50 coco/imagenet vs e0cb9f95@1000 (cost of dropping bird pretraining);
detr_birdr50_e14 vs detr_e12 (bird pretraining under DETR head) and vs e0cb9f95. Validation and zero-shot separately, size-binned
(>128 px marine animals).
Result: PENDING

## 54240165 (smoke) → 54240168 (train, afterok) + 54240235 (priors) → 54240236 (scoring, afterok) — 2026-12-04 — slurm/submit_geo_transfer{,_prior,_eval}.sh, branch species-geo-priors (worktree)
Session: Spatial/metadata experiments and agent persistence
Why: [geo priors E6] Ben: hold out the Gulf, train classifiers on non-Gulf data plus 0/10/25/50/100% of the available Gulf
flights, and compare the image classifier alone with the same classifier plus a GBIF+BOEM location prior. 9 classifiers
(hpg-b200, 1 GPU, 8h, max 3 at once, ~3.5h each), matching location encoders (CPU array 0-9), then one figure.
2 day-folds, 2,515 valid Gulf boxes, 30 flights. The prior's weight is tuned on non-Gulf crops only.
Outputs: /blue/ewhite/b.weinstein/BOEM/geo_priors/transfer/{manifest.csv,runs/,priors/,transfer_summary.csv,transfer_curve.png}
Update 2026-12-04 15:30: smoke 54240165 passed (4m55s). Priors 54240235: tasks 0,2,6,8 COMPLETED; 1,3,4,5,7,9 OUT_OF_MEMORY at 24GB
(cause not found; the probe runs the same training function in ~1GB). Those six resubmitted at 48GB as 54245745. Scoring 54240236 was
cancelled (its dependency could never be met) and resubmitted as 54245748, afterok on 54240168 and 54245745.
Update 2026-12-04 16:35: 54245745 tasks 1,3,4,5,7 COMPLETED (18-31GB); task 9 (four encoders, tunes the prior's weight) OUT_OF_MEMORY at 48GB.
Resubmitted at 128GB as 54254055. Scoring 54245748 cancelled and resubmitted as 54254056, afterok on 54240168 and 54254055.
Result (checked 2026-12-05 03:30): all COMPLETED. 9 classifiers 2h16-2h42 each; scoring 54254056 1m33 (22:51). On held-out Gulf days, boxes without
the 769-gull flight: image 33.5/42.1/46.3/49.2/47.9% at 0/10/25/50/100% Gulf flights; + GBIF+BOEM prior gains +5.3/+4.5/+4.8/+4.6/+8.0
(bootstrap over flights, all intervals above 0). Species average: 18.9 -> 22.7 at 0%, 30.0 -> 36.7 at 100%. The gain is about constant, not
larger with less local data; 10% of local flights alone beats the prior alone. Details: E6 in SPECIES_GEO_PRIORS_PLAN.md.
Next: Ben's call (possible-or-not prior, or another seed).

## 54240170 — 2026-12-04 — slurm/submit_geo_probe.sh (hpg-default, 16 CPU, 4h), branch species-geo-priors (worktree)
Session: Spatial/metadata experiments and agent persistence
Why: [geo priors E7] Ben: would the location prior stop a frigatebird being named in the unsurveyed middle of the Gulf? Keeps the
image scores of held-out frigatebird crops fixed, moves them over a lat/lon grid, and maps where the name flips.
Outputs: /blue/ewhite/b.weinstein/BOEM/geo_priors/probe/{probe_summary.csv,probe_July.png,probe_January.png,birds.png}
Result: COMPLETED. At the tuned strength (1) the current prior never blocks a frigatebird in the open Gulf (100% kept; 84% at strength 10), because
every species is near zero there. Flips happen in surveyed water: at their true W Florida locations 3 of 4 survive at strength 1. Adding
open-Gulf ship surveys made it worse (81% kept at strength 1); the effort gate recovers a little (86%). Only 4 usable birds.
Next: add to the report page with E6. Idea: a "possible or not" prior (capped penalty or per-species normalisation).

## 54434686 (smoke) → 54434687 (train, afterok) → 54434688 (score, aftercorr) → 54434689 (summary, afterany) — 2026-12-06 — slurm/submit_small_objects.sh --array=3 anchors_birdinit (2 B200 DDP, 36h), branch retinanet-small-objects @96bea60 — SUBMITTED
Session: boem-ea
Why: [small birds / flocks] Ben: combine the winning small-object arm (16 px anchors, 54238983 "anchors") with the new BOEM-clean general bird detector
init (54023561/bird-05-0.645.ckpt, lvd1689m weights; the init of 54157252 / scored as dinov3_birdclean_e10) instead of satellite sat493m. This is the
"repeat a winner from the general bird detector" step. Same recipe/data/schedule as the other small-object arms; flags --small-anchors --weights
facebook/dinov3-vitl16-pretrain-lvd1689m --init-checkpoint <54023561 ckpt>. Code change: --init-checkpoint is now loaded BEFORE the small-anchor FPN
level is added (the strict load would otherwise fail on the new stride-128 conv, which starts fresh as in the sat arm). Arms 0-2 are unaffected
(no init checkpoint).
Smoke: SMOKE=512, 1h, --array=3. Scores epoch 14 like the other arms.
Outputs: checkpoints /blue/ewhite/b.weinstein/BOEM/training/checkpoints/small_objects/anchors_birdinit/<comet id>/; scores
/blue/ewhite/b.weinstein/BOEM/architecture_comparison/small_objects/scores/anchors_birdinit/; table
/blue/ewhite/b.weinstein/BOEM/architecture_comparison/small_objects/summary_birdinit.{txt,csv} (baseline = dinov3_birdclean_e10, plus anchors (sat) and r50_prod).
Caveats: one seed; baseline birdclean is epoch 10 (min val_cls), this arm is epoch 14; general-detector init saw some BOEM validation tiles via its own
epoch pick (see 54327588), so validation may run slightly optimistic. Zero-shot is the clean comparison.
Next: smoke must log "Loaded .../54023561/bird-05-0.645.ckpt ... All keys matched" then the small_anchors sizes line on both ranks, 3 epochs, finite
losses. Then read summary_birdinit.txt: does anchors_birdinit beat birdclean (zero-shot 71.7 @0.854 IoU 0.3, validation 92.8 @0.95) at < 32 px and
> 10 birds/tile without more empty-tile false boxes (birdclean 0.49% tiles at P0.95)? If so it is the promotion candidate; re-derive the score cut.
Result (54434686-89), checked 2026-12-07 (boem-47): smoke passed, train COMPLETED, scored epoch14 (Comet e2bc547c610a4154b8dfd19cda35de5f,
  /blue/ewhite/b.weinstein/BOEM/training/checkpoints/small_objects/anchors_birdinit/e2bc547c610a4154b8dfd19cda35de5f/epoch14-val_cls0.0677.ckpt).
  Table /blue/ewhite/b.weinstein/BOEM/architecture_comparison/small_objects/summary_birdinit.txt.
  VALIDATION IoU0.3 @P0.95 vs birdclean e10: 93.7 vs 92.8 (+0.9 [+0.3,+1.8]); <16 px +2.9 [+1.3,+4.8]; 2-10 birds/tile +1.3;
  false boxes per 1000 empty tiles 9.8 vs 6.0.
  ZERO-SHOT IoU0.3 @P0.854: 71.5 vs birdclean 71.7 (-0.2 [-3.1,+2.1]), r50_prod 69.7. Visual check (26f0e34): pelican gains real;
  many "false" boxes are unlabelled birds on rooftop/pier frames, so zero-shot precision is understated.
  Zero-shot operating points (scripts/zero_shot_operating_points.py, IoU 0.3, 648 frames / 1,229 GT): at score >= 0.60 arm 3
  69.2% recall / 88.5% precision vs production-branch c6ecec12@0.60 66.2 / 88.5 (same precision, +3.0 recall); 0.65 67.0/90.3;
  0.70 63.7/92.3. False boxes on the 23 human-empty frames 18 vs 11 at 0.60.
  Ben, 2026-12-07: promote arm 3 as the production detector for BOEM 1.1; derive the gates on survey imagery first.
Next: review-load job below, then set the gates and release 1.1.

## 54520208 — 2026-12-07 — slurm/submit_review_load.sh (hpg-b200, 1 GPU, 16 CPU, 6h), branch promote-arm3-detector @560575f (worktree .claude/worktrees/promote-arm3, BOEM_DIR) — SUBMITTED
Session: boem-47
Why: [release 1.1] Ben: promote arm 3 (anchors_birdinit, e2bc547c/epoch14) and derive its detection gates on survey imagery before
tagging 1.1. Same 5,000 July frames (seed 0, x106.8), floor 0.40, same CropModel 0139af8c + T 4.4675 + H-CAST run_40306075 as 52348607,
so the c6ecec12/1968e962 rows in /blue/ewhite/b.weinstein/BOEM/review_load_by_threshold/summary_*.csv compare directly. Thresholds
now run to 0.80. Also the first end-to-end run of the release environment: DeepForest pinned to weecology/DeepForest
boem-dinov3-1473 @27dbb23e (main + #1473), small-anchor detection.load, input_size 1000 from the checkpoint.
Zero-shot half already done offline (see 54434686-89 Result): 0.60 matches c6ecec12@0.60 precision (88.5%) with +3.0 recall.
Next: compare survey review frames/boxes at 0.60-0.70 vs c6ecec12 (0.60 -> 1,815 frames / 2,136 boxes); pick the gate; spot-check
the band; set predict.min_score / active_learning / human_review min_detection_score; tag 1.1.
Result (54520208), checked 2026-12-07: COMPLETED 49m21s, exit 0:0. Release environment works end to end (pinned DeepForest,
  small-anchor load, input 1000). Survey review frames / boxes (5,000 frames x106.8), arm 3 vs c6ecec12 (52348607):
    thr    arm 3 e2bc547c        c6ecec12
    0.60   3,310 / 3,630         1,815 / 2,136
    0.65   2,669 / 2,883         1,281 / 1,495
    0.70   1,922 / 1,922           854 / 1,068
    0.80     854 /   854         (not run)
  Arm 3 flags ~1.5-2x more July frames at each threshold; 17-31 sample frames, so +/-40%. 0.60-0.70 band (20 boxes, montage
  /blue/ewhite/b.weinstein/BOEM/review_load_by_threshold/arm3_band_060_070.png): ~7 real animals (tern in flight, shark/dolphin
  shape, birds on water), ~8 clearly false (glint, foam, buoy, deck specks), rest ambiguous; one bird got two boxes twice.
  Throughput ~2.3x slower than R50 (49 min for one detector vs 42 min for two R50 in 52348607).
  Ben, 2026-12-07: gate 0.65 (zero-shot 67.0/90.3 beats c6ecec12@0.60 66.2/88.5 on both, for ~1.5x review load).
  PR #40 (branch promote-arm3-detector) sets the detector and all four gates.
Done 2026-12-07: #38, #39, #40, #41 merged; v1.1.0 released (https://github.com/weecology/BOEM/releases/tag/v1.1.0).
Next: re-benchmark predict.batch_size for ViT-L before the next full-survey run; the shared checkout still runs
  flat-drop-genus-sp config (c6ecec12 @0.60) until it is moved to main.

## (no job) — 2026-12-08 — Comet "production" tag for the webapp
Why: the BOEM-webapp landing page now shows metrics only from bw4sz/boem experiments tagged "production" (it showed the last-logged run).
Result: tagged detector e2bc547c610a4154b8dfd19cda35de5f (small_objects_anchors_birdinit, epoch14, v1.1.0) and flat classifier
  0139af8cad264f569519cd06074acd66 (faithful_warbler_7513). No experiment carried the tag before. H-CAST run_52121226 never logged
  to Comet, so it has no experiment to tag.
Next: every promotion runs `uv run python scripts/tag_production.py <detection|classification> <comet key>`, which moves the tag.

## (no job) — 2026-12-11 — webapp landing metrics at the production gate
Why: Ben questioned the landing page's detection Recall 93.9% (expected low 80s or less). It was DeepForest validate() box_recall
  on test_max_empty_0_25.csv at score_thresh 0.4, IoU 0.4: a mean of per-tile recall (weecology/DeepForest#1479, already filed
  2026-11-22), not pooled and not at the 0.65 gate. Observations card filtered score > 0.7 (hard-coded) while the gate is 0.65.
Result: logged 14 metrics to Comet e2bc547c610a4154b8dfd19cda35de5f with scripts/log_production_metrics.py (branch
  production-gate-metrics @0741003, worktree .claude/worktrees/production-gate-metrics). Gate 0.65, IoU 0.3, pooled:
    validation (14,692 tiles, 22,278 boxes): recall 70.9%, precision 98.7%, empty-frame accuracy 99.7% (3,673 empty tiles)
    zero-shot (648 frames, 1,229 boxes): recall 67.0%, precision 90.3% (reproduces the release numbers); empty-frame 60.9% on
    only 23 frames, unlabelled birds known, not shown on the page.
  For reference IoU 0.4 at 0.65: validation 70.5 / 98.0, zero-shot 61.9 / 83.5.
  BOEM-webapp branch production-gate-metrics @5c35648: detection panel reads the validation_gate_* metrics plus zero-shot recall,
  caption states gate and IoU, Observations filters score >= production_score_gate. Checked with streamlit AppTest on real Comet
  metrics + stand-in predictions (/tmp/claude-4736/-blue-ewhite-b-weinstein-src-BOEM/a9999715-7d9b-57a5-9b74-237816f99391/scratchpad/apptest.py).
Done 2026-12-11: Ben approved; both fast-forwarded to main (BOEM 0741003, BOEM-webapp 5c35648), branches deleted. The production
  host's cron (prepare_data.sh: git pull + prepare.py) picks it up; the page shows an error naming the missing metric if it pulls
  before prepare.py finishes.
  Every detector promotion: eval_detection_checkpoint.py + threshold_sweep.py, then log_production_metrics.py, then tag_production.py.

## 55422428 — 2026-12-12 — slurm/submit_arctic_benchmark.sh (arctic_bench, KAMERA fl103 C, 100 frames) — SUBMITTED
Session: boem-e8
Why: [arctic] NOAA 2025 bowhead zero-shot benchmark before the full 134k-frame array. Throughput, peak GPU memory, and
score distribution on 122 MP KAMERA frames with production v1.1.0 (e2bc547c + 0139af8c) at a 0.30 cache floor. Isolated
via arctic_config (Comet boem-arctic, no LS upload: all n=0). Branch arctic-bowhead, plan ARCTIC_BOWHEAD_PLAN.md.
Result: COMPLETED, rc 0, no LS upload. 100 frames in 508 s end-to-end (0.20 img/s incl. model load), peak GPU 42.0 GB
(too big for an L4: KAMERA needs B200). 58/100 frames have a box >=0.30 (364 boxes: 220 / 78 / 66 >=0.65 on 31 frames),
median box 42 px. Contact sheet: /blue/ewhite/b.weinstein/BOEM/arctic/benchmark/review/kamera_ge065.jpg. Eyeballed: mostly
ice floes again (up to 0.96, labelled Megaptera/Mola); possible real: 2 dark elongated shapes hauled out on ice (0.77,
0.74, seal-like), small pink/red blobs on water (0.95/0.74/0.69, bird-like), faint pale sub-surface shapes (0.83/0.80/0.71,
beluga/whale or sediment, unresolved).
Next: full zero-shot array submitted (55424018-55424059).

## 55422429 — 2026-12-12 — slurm/submit_arctic_benchmark.sh (arctic_bench, Nikon 208/104NCZ_8, 100 frames) — SUBMITTED
Session: boem-e8
Why: [arctic] Same as 55422428 for the Nikon Z8 camera (45 MP).
Result: COMPLETED, rc 0, no LS upload. 100 frames in 407 s end-to-end (0.25 img/s, INCLUDING model load + classifier;
pure predict rate not separated), peak GPU 18.7 GB. 69/100 frames have a box >=0.30 (649 boxes: 409 in 0.30-0.50, 145 in
0.50-0.65, 95 >=0.65 on 49 frames). Box size median 31 px, up to ~880 px. Contact sheet of the 95 >=0.65 crops:
/blue/ewhite/b.weinstein/BOEM/arctic/benchmark/review/nikon_ge065.jpg. Eyeballed (not annotated): ~70 are SEA-ICE floes
scoring up to 0.95 (labelled Megaptera/Mola/Morus/Ardea), ~15 small white blobs on dark water (plausibly birds), ~5-7 dark
shapes at ice edges/leads (plausibly seals/walrus), 2 brown objects on tundra; no obvious whale in the sample.
Next: ice is the dominant zero-shot false positive and the score gate does not separate it, so empty-frame screening
cannot run zero-shot. The first fine-tune round needs ice hard negatives. Wait for 55422428 (KAMERA) before sizing the array.


## 55424018 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_C) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250731_KAMERA_fl101_C (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog (gpu_watchdog@rc.ufl.edu email: 0% GPU for 1 h, docs.rc.ufl.edu/scheduler/idle_gpu_policy) after 6.6 h, most likely in the H-CAST stage (seen live in 55424056) before the cache write (InferenceCropDataset re-decoded the full frame per crop, GPU 0%); no cache. Rerun 55476020 cancelled; rerun as 55482118.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424019 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_L) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250731_KAMERA_fl101_L (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog (gpu_watchdog@rc.ufl.edu email: 0% GPU for 1 h, docs.rc.ufl.edu/scheduler/idle_gpu_policy) after 8.4 h, most likely in the H-CAST stage before the cache write (InferenceCropDataset re-decoded the full frame per crop, GPU 0%); no cache. Rerun 55476021 cancelled; rerun as 55482120.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424020 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_R) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250731_KAMERA_fl101_R (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog (gpu_watchdog@rc.ufl.edu email: 0% GPU for 1 h, docs.rc.ufl.edu/scheduler/idle_gpu_policy) after 8.8 h, most likely in the H-CAST stage before the cache write (InferenceCropDataset re-decoded the full frame per crop, GPU 0%); no cache. Rerun as 55482121.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424021 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250801_KAMERA_fl102_C) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250801_KAMERA_fl102_C (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog (gpu_watchdog@rc.ufl.edu email: 0% GPU for 1 h, docs.rc.ufl.edu/scheduler/idle_gpu_policy) ~8 h in, in the CPU-only crop export/report after the cache write. The cache was already complete (written once, after the whole pool): 36655 boxes >=0.30 on 3577 frames; 6252 boxes >=0.65 on 1993 frames. No throughput row. No rerun needed.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424022 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250801_KAMERA_fl102_L) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250801_KAMERA_fl102_L (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog (gpu_watchdog@rc.ufl.edu email: 0% GPU for 1 h, docs.rc.ufl.edu/scheduler/idle_gpu_policy) ~8 h in, in the CPU-only crop export/report after the cache write. The cache was already complete: 37874 boxes >=0.30 on 3511 frames; 6457 boxes >=0.65 on 1805 frames. No throughput row. No rerun needed.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424023 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250801_KAMERA_fl102_R) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250801_KAMERA_fl102_R (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog (gpu_watchdog@rc.ufl.edu email: 0% GPU for 1 h, docs.rc.ufl.edu/scheduler/idle_gpu_policy) ~7.5 h in, in the CPU-only crop export/report after the cache write. The cache was already complete: 35929 boxes >=0.30 on 3521 frames; 6540 boxes >=0.65 on 1953 frames. No throughput row. No rerun needed.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424024 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250801_NIKON_202_100NCZ_8) — COMPLETED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250801_NIKON_202_100NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: 5000 frames, 3.24 h (0.43 img/s), rc=0. Boxes >=0.30: 17,085 (>=0.65: 2,171); frames with a box >=0.30: 2,094 (42%), >=0.65: 937. Unreviewed zero-shot; the benchmark showed most >=0.65 boxes are sea ice. Cache: /blue/ewhite/b.weinstein/BOEM/arctic/imagery/<flight>/.prediction_cache/pool_predictions.csv
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424025 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250801_NIKON_202_101NCZ_8) — COMPLETED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250801_NIKON_202_101NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: 686 frames, 0.26 h (0.74 img/s), rc=0. Boxes >=0.30: 271 (>=0.65: 18); frames with a box >=0.30: 156 (23%), >=0.65: 17. Cache: /blue/ewhite/b.weinstein/BOEM/arctic/imagery/<flight>/.prediction_cache/pool_predictions.csv
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424026 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250802_NIKON_203_100NCZ_8) — COMPLETED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250802_NIKON_203_100NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: 5000 frames, 1.33 h (1.04 img/s), rc=0. Boxes >=0.30: 1,165 (>=0.65: 124); frames with a box >=0.30: 632 (13%), >=0.65: 95. Cache: /blue/ewhite/b.weinstein/BOEM/arctic/imagery/<flight>/.prediction_cache/pool_predictions.csv
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424027 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250802_NIKON_203_101NCZ_8) — COMPLETED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250802_NIKON_203_101NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: 2041 frames, 0.55 h (1.02 img/s), rc=0. Boxes >=0.30: 462 (>=0.65: 65); frames with a box >=0.30: 131 (6%), >=0.65: 29. Cache: /blue/ewhite/b.weinstein/BOEM/arctic/imagery/<flight>/.prediction_cache/pool_predictions.csv
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424028 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250803_KAMERA_fl103_C) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250803_KAMERA_fl103_C (arctic_config, cache floor 0.30, no LS upload).
Result: Cache complete (written 21:34): 42107 boxes >=0.30 on 5454 frames; 8915 boxes >=0.65 on 2722 frames. I then cancelled it (10.0 h) in the CPU-only post-cache stage, at 0% GPU, to free a GPU for reruns 55482122-27. Nothing lost; no throughput row.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424031 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250803_KAMERA_fl103_L) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250803_KAMERA_fl103_L (arctic_config, cache floor 0.30, no LS upload).
Result: Cache complete (written 22:28): 43216 boxes >=0.30 on 5474 frames; 8796 boxes >=0.65 on 2695 frames. Then CANCELLED by the idle-GPU watchdog (10.7 h) in the CPU-only post-cache stage. Nothing lost; no throughput row.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424032 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250803_KAMERA_fl103_R) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250803_KAMERA_fl103_R (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog after 9.7 h with NO cache (old code; stalled in the per-crop decode stages). Rerun with the fixed code as 55506996.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424034 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250803_NIKON_204_101NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250803_NIKON_204_101NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Done rc=0, 2477 frames in 9713 s (0.26 img/s). Cache: 12906 boxes >=0.30 on 1131 frames; 1574 boxes >=0.65 on 635 frames.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424035 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250803_NIKON_204_102NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250803_NIKON_204_102NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Done rc=0, 1309 frames in 1655 s (0.79 img/s). Cache: 502 boxes >=0.30 on 309 frames; 38 boxes >=0.65 on 34 frames.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424041 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_C) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250808_KAMERA_fl104_C (arctic_config, cache floor 0.30, no LS upload).
Result: OUT_OF_MEMORY after ~1.5 min at 40 GB (my mistake: I lowered all pending jobs to 40 GB; KAMERA peaks at 42 GB). Rerun at 80 GB as 55476022.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424042 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_L) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250808_KAMERA_fl104_L (arctic_config, cache floor 0.30, no LS upload).
Result: OUT_OF_MEMORY after ~1.5 min at 40 GB (my mistake: I lowered all pending jobs to 40 GB; KAMERA peaks at 42 GB). Rerun at 80 GB as 55476023.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424043 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_R) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250808_KAMERA_fl104_R (arctic_config, cache floor 0.30, no LS upload).
Result: OUT_OF_MEMORY after ~1.5 min at 40 GB (my mistake: I lowered all pending jobs to 40 GB; KAMERA peaks at 42 GB). Rerun at 80 GB as 55476024.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424044 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_NIKON_205_102NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250808_NIKON_205_102NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Done rc=0, 143 frames in 253 s (0.57 img/s). Cache: 126 boxes >=0.30 on 71 frames; 11 boxes >=0.65 on 11 frames.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424045 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250809_NIKON_206_102NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250809_NIKON_206_102NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Cache complete (written 21:16): 15599 boxes >=0.30 on 2110 frames; 1938 boxes >=0.65 on 909 frames. I then cancelled it (2.5 h) in the CPU-only post-cache stage, at 0% GPU, to free a GPU. Nothing lost; no throughput row.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424046 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250809_NIKON_206_103NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250809_NIKON_206_103NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: (pending) /blue/ewhite/b.weinstein/BOEM/arctic/zeroshot_throughput.csv
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424047 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250812_NIKON_207_103NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250812_NIKON_207_103NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Done rc=0, 647 frames in 1140 s (0.57 img/s). Cache: 758 boxes >=0.30 on 250 frames; 34 boxes >=0.65 on 29 frames.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424049 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250812_NIKON_207_104NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250812_NIKON_207_104NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by the idle-GPU watchdog (gpu_watchdog@rc.ufl.edu email: 0% GPU for 1 h, docs.rc.ufl.edu/scheduler/idle_gpu_policy) after 3.0 h, in the CPU-only crop export/report after the cache write; the cache was written at 20:07, 39 min before the kill, and is complete: 17474 boxes >=0.30 on 2301 frames; 2860 boxes >=0.65 on 1127 frames. No throughput row. No rerun needed; test-set flight.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424050 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250813_NIKON_208_104NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250813_NIKON_208_104NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Cache complete (written 22:58): 34110 boxes >=0.30 on 3630 frames; 5681 boxes >=0.65 on 2330 frames. Then CANCELLED by the idle-GPU watchdog (4.4 h) in the CPU-only post-cache stage. Nothing lost; no throughput row.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424051 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250813_NIKON_208_105NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250813_NIKON_208_105NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: (pending) /blue/ewhite/b.weinstein/BOEM/arctic/zeroshot_throughput.csv
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424053 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250813_NIKON_208_106NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250813_NIKON_208_106NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by me while pending (never ran): it would have hit the idle-GPU kill. Rerun with the H-CAST fix + cache_only=True as 55482125.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424054 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250814_NIKON_209_106NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250814_NIKON_209_106NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by me while pending (never ran): it would have hit the idle-GPU kill. Rerun with the H-CAST fix + cache_only=True as 55482126.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424056 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250821_NIKON_210_106NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250821_NIKON_210_106NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Cache complete (written 21:05), surviving the old slow H-CAST stage: 36120 boxes >=0.30 on 4246 frames; 6879 boxes >=0.65 on 2436 frames. I then cancelled it (3.9 h) in the CPU-only post-cache stage, at 0% GPU. Last test flight: the 1,500-frame test set was uploaded to LS 226 (see the ARCTIC_BOWHEAD_PLAN.md Phase 2 status).
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424057 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250821_NIKON_210_107NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250821_NIKON_210_107NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Done rc=0, 33 frames in 218 s (0.15 img/s). Cache: 70 boxes >=0.30 on 29 frames; 4 boxes >=0.65 on 4 frames.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424058 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250821_NIKON_210_108NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250821_NIKON_210_108NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: Done rc=0, 2397 frames in 3687 s (0.65 img/s). Cache: 3817 boxes >=0.30 on 845 frames; 301 boxes >=0.65 on 182 frames.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## 55424059 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250822_NIKON_211_108NCZ_8) — SUBMITTED
Session: boem-3e (was boem-e8; Claude server restarted 2026-12-12, jobs survived)
Why: [arctic] Full zero-shot pass of production v1.1.0 over flight 20250822_NIKON_211_108NCZ_8 (arctic_config, cache floor 0.30, no LS upload).
Result: CANCELLED by me while pending (never ran): it would have hit the idle-GPU kill. Rerun with the H-CAST fix + cache_only=True as 55482127.
Next: report_only=True at the Arctic gate once it is derived on the test set; per-flight pool feeds test-set and arm-C sampling.

## (no job) — 2026-12-12 — [arctic] queue memory, test flights, LS Test project, webapp env config
Session: boem-3e
Why: Ben (after the Claude server restart): lower memory so jobs run faster; pick test flights now; full species from the start
  (no coarse classes); reuse the Gulf LS server image folder; drop the Nikon position gap; work on the webapp.
Result: 18 pending arctic_zs jobs lowered 120 -> 40 GB in place (scontrol, same job IDs; peak RSS was 19-24 GB). The group's
  10-GPU cap, not memory, now limits concurrency. Non-test pending jobs set nice=1000 so test flights 207/210 run first.
  Test flights (whole flights held out): KAMERA fl102 C/L/R, Nikon 207 (103,104) and 210 (106,107,108).
  arctic_taxonomy.json = Gulf tree + 27 Arctic taxa (scripts/arctic_taxonomy.py); LS taxonomy URL now configurable.
  LS project 226 "NOAA Bowhead 2025 - Test" created (empty), Arctic taxonomy, shared BOEM image folder.
  BOEM branch arctic-bowhead @ worktree .claude/worktrees/arctic-bowhead.
  BOEM-webapp branch site-config-env (clone /blue/ewhite/b.weinstein/src/BOEM-webapp): Comet project, allowlist, titles and a
  fallback SCORE_GATE from env; checked with prepare.py + AppTest against boem-arctic (all pages render; landing shows no
  performance numbers for Arctic). Not merged, not deployed.
Next: when the fl102/207/210 caches exist, run scripts/arctic_test_sample.py, then --upload. Ben: merge webapp branch + approve the
  second instance on the host.


## 55470296 — 2026-12-12 — slurm/arctic_finetune_detector.sh (arctic_ft, arm-D-llm round 0) — SUBMITTED
Session: boem-3e
Why: [arctic] Arm D (Ben, 2026-12-12): LLM-assisted annotation with no human in the loop. Claude reviewed every cached box >=0.30
  in 300 random frames with a box >=0.65 (non-test Nikon flights 202/203/204): 3,886 boxes -> 47 Animal (39 beluga, 7 seal,
  1 bird), 1,734 FalsePositive (ice), 2,105 Uncertain (median 17 px, dropped with their tiles). Labels:
  /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_0/labels.csv. Tiles: 27 animal windows (44 boxes), 1,215 ice hard-negative, 661 water; train/val 80/20 by frame.
  Fine-tune e2bc547c, 8 epochs, SGD lr 0.002 cosine, positives x10, + 2,000 Gulf train tiles/epoch against forgetting.
Result: FAILED in 17 s: ImportError src.detection (repo root not on sys.path). Rerun as 55476027.
Next: compare before/after: ice FP per val negative tile, Gulf val pooled recall/precision @0.65 IoU 0.3. Arctic val has 3 animal
  boxes, so its recall is not a result. Real test = LS 226 human test set once labeled.

## 55476020 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_C) — SUBMITTED (rerun, 80 GB)
Session: boem-3e
Why: [arctic] Rerun of the full zero-shot pass for 20250731_KAMERA_fl101_C: root-cancelled 55424018 mid-prediction, no cache. KAMERA now 80 GB (benchmark peak 42 GB).
Result: CANCELLED by me after 1.3 h: it ran the old H-CAST code and would stall at 0% GPU after detection like 55424018. Rerun as 55482118.
Next: as for the other arctic_zs jobs.

## 55476021 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_L) — SUBMITTED (rerun, 80 GB)
Session: boem-3e
Why: [arctic] Rerun of the full zero-shot pass for 20250731_KAMERA_fl101_L: root-cancelled 55424019 mid-prediction, no cache. KAMERA now 80 GB (benchmark peak 42 GB).
Result: CANCELLED by me after 0.9 h (old H-CAST code, same stall). Rerun as 55482120.
Next: as for the other arctic_zs jobs.

## 55476022 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_C) — SUBMITTED (rerun, 80 GB)
Session: boem-3e
Why: [arctic] Rerun of the full zero-shot pass for 20250808_KAMERA_fl104_C: OOM at 40 GB in 55424041-43. KAMERA now 80 GB (benchmark peak 42 GB).
Result: CANCELLED by me after 0.6 h (old H-CAST code, same stall). Rerun as 55482122.
Next: as for the other arctic_zs jobs.

## 55476023 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_L) — SUBMITTED (rerun, 80 GB)
Session: boem-3e
Why: [arctic] Rerun of the full zero-shot pass for 20250808_KAMERA_fl104_L: OOM at 40 GB in 55424041-43. KAMERA now 80 GB (benchmark peak 42 GB).
Result: CANCELLED by me after 0.2 h (old H-CAST code, same stall). Rerun as 55482123.
Next: as for the other arctic_zs jobs.

## 55476024 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_R) — SUBMITTED (rerun, 80 GB)
Session: boem-3e
Why: [arctic] Rerun of the full zero-shot pass for 20250808_KAMERA_fl104_R: OOM at 40 GB in 55424041-43. KAMERA now 80 GB (benchmark peak 42 GB).
Result: CANCELLED by me while pending (never ran). Rerun as 55482124.
Next: as for the other arctic_zs jobs.

## 55476027 — 2026-12-12 — slurm/arctic_finetune_detector.sh (arctic_ft, arm-D-llm round 0) — SUBMITTED (rerun of 55470296)
Session: boem-3e
Why: [arctic] Same as 55470296, which failed in 17 s: ImportError for src.detection when run as a file (repo root not on
  sys.path). Fixed with PYTHONPATH=. in slurm/arctic_finetune_detector.sh; --help checked.
Result: COMPLETED in 51 min (8 epochs). Checkpoint /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_0/checkpoints/arm-D-llm_afecd4ee.ckpt (history arm-D-llm_afecd4ee.json; Comet boem-arctic afecd4ee968d4241b72c14ecdffa599d). Pooled @0.65, IoU 0.3, before -> after epoch 8:
  ice FP per Arctic val-negative tile 0.167 (50 FP / 299 tiles) -> 0.013 (4 FP), flat from epoch 2 (epoch 1: 0.007);
  Gulf val (2,000 tiles, 3,105 GT) recall 0.708 -> 0.739 and precision 0.987 -> 0.980, so no forgetting (recall rose);
  Arctic val animals 0/3 before and after (n=3, not a result).
Next: see 55470296.

## 55482118 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_C) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424018/55476020. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 21077 s (4681 frames, 0.22 img/s, cache_only). It survived DeepForest's slow flat crop-model stage (0-2% GPU, ~22 frames/min) without a watchdog kill. Cache: 80233 boxes >=0.30 on 3885 frames; 12368 boxes >=0.65 on 3091 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482120 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_L) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424019/55476021. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 22829 s (4681 frames, 0.21 img/s, cache_only); survived the crop-model stage. Cache: 96406 boxes >=0.30 on 4071 frames; 15994 boxes >=0.65 on 3383 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482121 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250731_KAMERA_fl101_R) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424020. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 22356 s (4681 frames, 0.21 img/s, cache_only); survived the crop-model stage. Cache: 92681 boxes >=0.30 on 3997 frames; 14802 boxes >=0.65 on 3223 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482122 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_C) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424041/55476022. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 25795 s (10092 frames, 0.39 img/s, cache_only, 80 GB OK). Cache: 31126 boxes >=0.30 on 3763 frames; 4882 boxes >=0.65 on 1228 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482123 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_L) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424042/55476023. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 26630 s (10092 frames, 0.38 img/s, cache_only, 80 GB OK). Cache: 33269 boxes >=0.30 on 3625 frames; 5408 boxes >=0.65 on 1247 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482124 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250808_KAMERA_fl104_R) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424043/55476024. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 15441 s (5367 frames, 0.35 img/s, cache_only). Cache: 28763 boxes >=0.30 on 2380 frames; 4976 boxes >=0.65 on 1074 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482125 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250813_NIKON_208_106NCZ_8) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424053. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 1457 s (1202 frames, 0.82 img/s, cache_only). Cache: 2977 boxes >=0.30 on 406 frames; 512 boxes >=0.65 on 223 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482126 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250814_NIKON_209_106NCZ_8) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424054. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 5867 s (3764 frames, 0.64 img/s, cache_only). Cache: 18705 boxes >=0.30 on 1615 frames; 2214 boxes >=0.65 on 908 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55482127 — 2026-12-12 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250822_NIKON_211_108NCZ_8) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424059. HiPerGator cancels GPU jobs at 0% for 1 h. Fixes (arctic-bowhead): H-CAST decodes each frame
  once, not once per crop (src/hierarchical.py); cache_only=True ends the job after .prediction_cache is written.
Result: COMPLETED rc=0 in 5544 s (3114 frames, 0.56 img/s, cache_only). Cache: 23721 boxes >=0.30 on 2810 frames; 3218 boxes >=0.65 on 1673 frames.
Next: report_only=True (CPU job) at the Arctic gate; per-flight pool feeds test-set and arm-C sampling.

## 55506996 — 2026-12-13 — slurm/submit_arctic_zeroshot.sh (arctic_zs, 20250803_KAMERA_fl103_R) — SUBMITTED (rerun, idle-GPU fix)
Session: boem-3e
Why: [arctic] Rerun of 55424032, which the idle-GPU watchdog killed with no cache. Fixed code (H-CAST decodes each frame once; cache_only=True).
  Still exposed: DeepForest's flat crop-model stage reads every crop with a rasterio window (one JPEG decode per crop), at ~0-2% GPU.
Result: COMPLETED rc=0 in 27205 s (9646 frames, 0.35 img/s, cache_only); survived the flat crop-model stage. Cache: 41562 boxes >=0.30 on 5361 frames; 8814 boxes >=0.65 on 2889 frames. Last flight: all 31 Arctic flights now cached (imagery/reports/ is pipeline output, not a flight; earlier '32' counts were wrong). Summary: scripts/arctic_zeroshot_summary.py -> /blue/ewhite/b.weinstein/BOEM/arctic/zeroshot_summary.csv: 134,209 frames, 790,493 boxes >=0.30, 132,333 boxes >=0.65 on 39,205 frames (29.2%), mostly ice per the arm-D review.
Next: report_only=True (CPU job) at the Arctic gate.

## 55545758 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, smoke: e2bc547c on 200 held-in frames)
Session: boem-3e
Why: [arctic] Arm D round 1 and Ben's zero-shot vs arm-D comparison need detection-only passes (scripts/arctic_detect.py, no classifiers).
  This one runs the production detector e2bc547c on 200 frames (100 fl101_C, 100 Nikon 208_104, seed 20261213) and must reproduce the
  zero-shot caches. If it does, the caches are a valid baseline and only arm D needs a full pass. Out: arctic/experiments/llm_arm/round_1/smoke/.
Result: OUT_OF_MEMORY in 70 s at 64 GB: in DeepForest's batch strategy, --batch-size 16 means 16 whole KAMERA frames, decoded by 7 workers. Default is now 1, as in the pipeline. Rerun as 55545892.
Next: compare to pool_predictions.csv on the same frames, then submit arm D over the held-in flights.

## 55545759 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, smoke: arm-D-llm_afecd4ee on the same 200 frames)
Session: boem-3e
Why: [arctic] The same 200 frames with the arm-D round-0 checkpoint: early count/size comparison and the throughput for sizing the full held-in pass.
Result: OUT_OF_MEMORY in 82 s, same cause. Rerun as 55545893.
Next: full held-in pass with arm D, one job per flight.

## 55545892 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, smoke: e2bc547c on 200 held-in frames, batch 1)
Session: boem-3e
Why: [arctic] Rerun of 55545758 at batch size 1 (the pipeline's setting). Must reproduce the zero-shot caches on these frames.
Result: COMPLETED in 6 min. KAMERA fl101_C reproduces the zero-shot cache exactly (1,720/1,720 boxes, same coordinates and scores). Nikon 208_104 has the same 720 boxes and scores, but coordinates are shifted by whole 1000 px patches (250 lie outside the frame): one predict call mixed KAMERA and Nikon frames, and DeepForest's batch strategy lays out every frame's grid from one size. Fixed: arctic_detect.py chunks per flight. Nikon rows dropped and rerun as 55546344.
Next: compare to pool_predictions.csv, then the full held-in arm-D pass.

## 55545893 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, smoke: arm-D-llm_afecd4ee on the same 200 frames, batch 1)
Session: boem-3e
Why: [arctic] Rerun of 55545759 at batch size 1. Gives the early count/size comparison and the throughput for sizing the full pass.
Result: COMPLETED in 6 min (~0.6 s/frame including load). KAMERA rows kept; Nikon rows dropped (same patch-shift bug) and rerun as 55546345.
Next: full held-in pass with arm D, one job per flight.

## 55546043-55546046 — 2026-12-13 — slurm/arctic_detect.sh (arctic_fl0, fast-loop round 0: arm-D-llm_afecd4ee on 8,617 candidate frames, 4 parts)
Session: boem-00
Why: [arctic] Ben 2026-12-13: stop waiting for the LS 226 test labels; run Training/Review rounds alongside them. The Gulf
  heuristics flag 96% of detected Arctic frames as uncertain (classifiers know only Gulf species), so round 0 selects on
  arm-D detection scores. Candidates (scripts/arctic_fastloop.py candidates --round 0): per held-in flight 300 frames with a
  zero-shot box >= 0.30 + 100 uniform, excluding test and arm-D frames. Out: arctic/experiments/fastloop/round_0/detections/part{0-3}.csv.
Result: CANCELLED by me ~1 h in, unused: Ben replaced the fast-loop design the same day with 50-frame arms A/B/C scored on the
  zero-shot caches (no GPU needed). Partial outputs in arctic/experiments/fastloop/round_0/detections/ (resumable, not needed).
Next: none. Round 0 is LS 227, see ARCTIC_BOWHEAD_PLAN.md 'Phase 4 rounds'.

## 55546344 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, smoke: e2bc547c on the 100 Nikon 208_104 frames, per-flight chunks)
Session: boem-3e
Why: [arctic] Rerun of 55545892's Nikon half after fixing the mixed-size patch shift. Must reproduce the 208_104 zero-shot cache.
Result: COMPLETED in 2.6 min. With per-flight chunks, Nikon 208_104 reproduces the zero-shot cache exactly (720/720 boxes, same coordinates and scores); KAMERA fl101_C did already (1,720/1,720). The zero-shot caches are a valid baseline for arm D.
Next: comparison table, then the full held-in arm-D pass.

## 55546345 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, smoke: arm-D on the 100 Nikon 208_104 frames, per-flight chunks)
Session: boem-3e
Why: [arctic] Rerun of 55545893's Nikon half after the same fix.
Result: COMPLETED in 2.7 min. Smoke comparison, 200 unseen frames (100 fl101_C + 100 208_104), arm D vs zero-shot: @0.65, 43 vs 400 boxes (0.22 vs 2.00/frame) and 16.5% vs 59.0% of frames with a box; median box sqrt(area) 42.8 vs 72.7 px, >128 px 7% vs 25%. @0.30, 285 vs 2,440 boxes. Table: arctic/experiments/llm_arm/round_1/smoke/comparison.csv.
Next: comparison table.

## 55546626 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250731_KAMERA_fl101_C, 4681 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250731_KAMERA_fl101_C.csv
Result: COMPLETED in 02:47:52; all 4681 frames. Arm D: 13371 boxes >=0.30 on 2897 frames; 2330 boxes >=0.65 on 1333 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546627 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250731_KAMERA_fl101_L, 4681 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250731_KAMERA_fl101_L.csv
Result: COMPLETED in 02:43:54; all 4681 frames. Arm D: 16729 boxes >=0.30 on 3145 frames; 3203 boxes >=0.65 on 1597 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546628 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250731_KAMERA_fl101_R, 4681 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250731_KAMERA_fl101_R.csv
Result: COMPLETED in 02:41:58; all 4681 frames. Arm D: 15270 boxes >=0.30 on 3064 frames; 2686 boxes >=0.65 on 1460 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546629 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250801_NIKON_202_100NCZ_8, 5000 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250801_NIKON_202_100NCZ_8.csv
Result: COMPLETED in 01:10:41; all 5000 frames. Arm D: 894 boxes >=0.30 on 389 frames; 126 boxes >=0.65 on 71 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546630 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250801_NIKON_202_101NCZ_8, 686 frames, 1h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250801_NIKON_202_101NCZ_8.csv
Result: COMPLETED in 00:10:43; all 686 frames. Arm D: 47 boxes >=0.30 on 22 frames; 13 boxes >=0.65 on 9 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546631 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250802_NIKON_203_100NCZ_8, 5000 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250802_NIKON_203_100NCZ_8.csv
Result: COMPLETED in 01:12:18; all 5000 frames. Arm D: 85 boxes >=0.30 on 70 frames; 15 boxes >=0.65 on 15 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546632 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250802_NIKON_203_101NCZ_8, 2041 frames, 2h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250802_NIKON_203_101NCZ_8.csv
Result: COMPLETED in 00:30:31; all 2041 frames. Arm D: 56 boxes >=0.30 on 18 frames; 19 boxes >=0.65 on 4 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546633 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250803_KAMERA_fl103_C, 9646 frames, 6h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250803_KAMERA_fl103_C.csv
Result: COMPLETED in 05:33:34 (resume job 55575812 found nothing left). Flight complete (9646/9646 frames): 19150 boxes >=0.30 on 3870 frames; 4911 boxes >=0.65 on 1681 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546636 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250803_KAMERA_fl103_L, 9645 frames, 6h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250803_KAMERA_fl103_L.csv
Result: COMPLETED in 05:38:33 (resume job 55575813 found nothing left). Flight complete (9645/9645 frames): 19413 boxes >=0.30 on 3842 frames; 4350 boxes >=0.65 on 1655 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546637 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250803_KAMERA_fl103_R, 9646 frames, 6h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250803_KAMERA_fl103_R.csv
Result: COMPLETED in 05:43:35 (resume job 55575814 found nothing left). Flight complete (9646/9646 frames): 18214 boxes >=0.30 on 3658 frames; 3809 boxes >=0.65 on 1633 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546639 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250803_NIKON_204_101NCZ_8, 2477 frames, 2h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250803_NIKON_204_101NCZ_8.csv
Result: COMPLETED in 00:36:37; all 2477 frames. Arm D: 905 boxes >=0.30 on 555 frames; 129 boxes >=0.65 on 118 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546640 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250803_NIKON_204_102NCZ_8, 1309 frames, 1h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250803_NIKON_204_102NCZ_8.csv
Result: COMPLETED in 00:20:07; all 1309 frames. Arm D: 139 boxes >=0.30 on 107 frames; 14 boxes >=0.65 on 14 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546641 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250808_KAMERA_fl104_C, 10092 frames, 6h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250808_KAMERA_fl104_C.csv
Result: COMPLETED in 05:51:18 (resume job 55575815 found nothing left). Flight complete (10092/10092 frames): 6798 boxes >=0.30 on 2384 frames; 1157 boxes >=0.65 on 712 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546642 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250808_KAMERA_fl104_L, 10092 frames, 6h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250808_KAMERA_fl104_L.csv
Result: TIMEOUT in 06:00:24. Finished by resume job 55575816. Flight complete (10092/10092 frames): 6873 boxes >=0.30 on 2348 frames; 1244 boxes >=0.65 on 697 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546643 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250808_KAMERA_fl104_R, 5367 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250808_KAMERA_fl104_R.csv
Result: TIMEOUT in 03:00:16. Finished by resume job 55575817. Flight complete (5367/5367 frames): 5629 boxes >=0.30 on 1552 frames; 998 boxes >=0.65 on 588 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546644 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250808_NIKON_205_102NCZ_8, 143 frames, 1h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250808_NIKON_205_102NCZ_8.csv
Result: COMPLETED in 00:02:52; all 143 frames. Arm D: 42 boxes >=0.30 on 35 frames; 6 boxes >=0.65 on 6 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546645 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250809_NIKON_206_102NCZ_8, 5000 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250809_NIKON_206_102NCZ_8.csv
Result: COMPLETED in 01:12:16; all 5000 frames. Arm D: 943 boxes >=0.30 on 578 frames; 92 boxes >=0.65 on 80 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546646 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250809_NIKON_206_103NCZ_8, 2897 frames, 2h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250809_NIKON_206_103NCZ_8.csv
Result: COMPLETED in 00:43:05; all 2897 frames. Arm D: 67 boxes >=0.30 on 57 frames; 9 boxes >=0.65 on 9 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546647 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250813_NIKON_208_104NCZ_8, 5000 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250813_NIKON_208_104NCZ_8.csv
Result: COMPLETED in 01:13:20; all 5000 frames. Arm D: 1503 boxes >=0.30 on 1016 frames; 226 boxes >=0.65 on 208 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546648 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250813_NIKON_208_105NCZ_8, 662 frames, 1h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250813_NIKON_208_105NCZ_8.csv
Result: COMPLETED in 00:10:27; all 662 frames. Arm D: 262 boxes >=0.30 on 190 frames; 43 boxes >=0.65 on 37 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546649 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250813_NIKON_208_106NCZ_8, 1202 frames, 1h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250813_NIKON_208_106NCZ_8.csv
Result: COMPLETED in 00:18:15; all 1202 frames. Arm D: 188 boxes >=0.30 on 129 frames; 34 boxes >=0.65 on 31 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546650 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250814_NIKON_209_106NCZ_8, 3764 frames, 3h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250814_NIKON_209_106NCZ_8.csv
Result: COMPLETED in 00:55:35; all 3764 frames. Arm D: 786 boxes >=0.30 on 568 frames; 105 boxes >=0.65 on 90 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55546651 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1, 20250822_NIKON_211_108NCZ_8, 3114 frames, 2h)
Session: boem-3e
Why: [arctic] Arm D round 1 (Ben, 2026-12-13): detection-only pass of arm-D-llm_afecd4ee over the held-in flight, floor 0.30, per-flight chunks
  (resumable). It feeds the zero-shot vs arm-D count/size comparison and the round-1 LLM review selection. Out: arctic/experiments/llm_arm/round_1/predictions/20250822_NIKON_211_108NCZ_8.csv
Result: COMPLETED in 00:45:25; all 3114 frames. Arm D: 1782 boxes >=0.30 on 1156 frames; 288 boxes >=0.65 on 258 frames.
Next: compare with scripts/arctic_compare_detections.py; select round-1 frames.

## 55575812 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1 continuation, 20250803_KAMERA_fl103_C)
Session: boem-3e
Why: [arctic] Resume of 55546633 (afterany dependency). KAMERA runs ~1,700 frames/h, so the 6 h (fl104_R: 3 h) limits were too tight; the script resumes from
  the last 200-frame chunk. Exits immediately if 55546633 finished the flight.
Result: COMPLETED in 00:01:17; resumed 55546633 to 9646/9646 frames.
Next: full comparison and round-1 selection once all 23 flights are complete.

## 55575813 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1 continuation, 20250803_KAMERA_fl103_L)
Session: boem-3e
Why: [arctic] Resume of 55546636 (afterany dependency). KAMERA runs ~1,700 frames/h, so the 6 h (fl104_R: 3 h) limits were too tight; the script resumes from
  the last 200-frame chunk. Exits immediately if 55546636 finished the flight.
Result: COMPLETED in 00:00:56; resumed 55546636 to 9645/9645 frames.
Next: full comparison and round-1 selection once all 23 flights are complete.

## 55575814 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1 continuation, 20250803_KAMERA_fl103_R)
Session: boem-3e
Why: [arctic] Resume of 55546637 (afterany dependency). KAMERA runs ~1,700 frames/h, so the 6 h (fl104_R: 3 h) limits were too tight; the script resumes from
  the last 200-frame chunk. Exits immediately if 55546637 finished the flight.
Result: COMPLETED in 00:01:02; resumed 55546637 to 9646/9646 frames.
Next: full comparison and round-1 selection once all 23 flights are complete.

## 55575815 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1 continuation, 20250808_KAMERA_fl104_C)
Session: boem-3e
Why: [arctic] Resume of 55546641 (afterany dependency). KAMERA runs ~1,700 frames/h, so the 6 h (fl104_R: 3 h) limits were too tight; the script resumes from
  the last 200-frame chunk. Exits immediately if 55546641 finished the flight.
Result: COMPLETED in 00:00:56; resumed 55546641 to 10092/10092 frames.
Next: full comparison and round-1 selection once all 23 flights are complete.

## 55575816 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1 continuation, 20250808_KAMERA_fl104_L)
Session: boem-3e
Why: [arctic] Resume of 55546642 (afterany dependency). KAMERA runs ~1,700 frames/h, so the 6 h (fl104_R: 3 h) limits were too tight; the script resumes from
  the last 200-frame chunk. Exits immediately if 55546642 finished the flight.
Result: COMPLETED in 00:04:40; resumed 55546642 to 10092/10092 frames.
Next: full comparison and round-1 selection once all 23 flights are complete.

## 55575817 — 2026-12-13 — slurm/arctic_detect.sh (arctic_det, arm-D round 1 continuation, 20250808_KAMERA_fl104_R)
Session: boem-3e
Why: [arctic] Resume of 55546643 (afterany dependency). KAMERA runs ~1,700 frames/h, so the 6 h (fl104_R: 3 h) limits were too tight; the script resumes from
  the last 200-frame chunk. Exits immediately if 55546643 finished the flight.
Result: COMPLETED in 00:13:53; resumed 55546643 to 5367/5367 frames.
Next: full comparison and round-1 selection once all 23 flights are complete.

## (no job) — 2026-12-14 — "BOEM Metric" Google Doc: Refined Model column for v1.1.0
Why: Ben asked to start filling the Refined Model column of the BOEM Metric doc (Drive 11vW9WByJ0qh3brrYqEVHI_5yaMX2_Fx48kEG-LtrFc0)
  for the current production model, measured the same way as the Initial column (definitions: the 40994108 entry above).
Result (no GPU; existing sweep JSONs + scripts/survey_metrics.py 0139af8cad264f569519cd06074acd66 on corpus_abundance.pre_july.csv,
  the same abundance weights as the initial 79.9/79.5):
  Detection, zero-shot holdout (648 frames, 1,229 animals), IoU 0.4, threshold_sweep JSONs:
    initial a09c6933 @0.70: frame recall 75.8, box precision 90.2, box recall 44.3
    v1.1.0  e2bc547c @0.65: frame recall 97.3, box precision 85.0, box recall 61.9
      (/blue/ewhite/b.weinstein/BOEM/architecture_comparison/small_objects/scores/anchors_birdinit/threshold_sweep_anchors_birdinit.json)
    same model @0.70: 94.4 / 87.3 / 59.3. At IoU 0.3 @0.65: box recall 67.0 / precision 90.3 (the release numbers).
  Empty frame: initial 99.9 was a training log; v1.1.0 validation empty-tile accuracy @0.65 = 99.7 (3,673 empty tiles).
  Classification: H-CAST run_52121226 Species/Genus/Family@1 77.4 / 81.8 / 87.9, 72 species heads (initial H-CAST 39614374:
    76.7 / 82.2 / 89.1, 68). Different val sets; not a fair head-to-head. Flat 0139af8c 78.2 (73 classes).
  Flat 0139af8c abundance: rank-10 83.7 (abundance-weighted; initial a3dc30a0 79.9), 90% abundance 82.6 over 22 species
    (initial 79.5); tail 48 species 54.2 macro (initial 49.9). Pelecanus occidentalis 0.24 -> 0.85; Tursiops 0.38 (26 val crops).
  Time per TB: not measured for v1.1.0. R50 benchmark: 12.7 h/TB B200, 67 h/TB L4 (detection only). ViT-L ~2.3x slower in 54520208
    (one rough job), so expect ~29 h/TB on B200. The doc's 49.9 GPU-h/TB initial number has no source found in this ledger.
Next: benchmark v1.1.0 throughput (predict.batch_size re-benchmark is already an open item); Ben decides which recall row the doc shows.

## 55691664 — 2026-12-14 — slurm/arctic_finetune_detector.sh (arctic_ft, arm-D-llm round 1) — SUBMITTED
Session: boem-d4
Why: [arctic] Arm D round 1 fine-tune. Same 300-frame step as round 0 (300 random held-in frames with an arm-D box >=0.65; 2,085 boxes LLM-reviewed in 3 passes:
  454 Animal (325 bird incl. a 264-bird raft, 57 seal, 53 beluga, 19 marine mammal), 1,259 FalsePositive, 372 Uncertain). Init e2bc547c (same as round 0, so
  r0 vs r1 differ only in data), trained on round 0 + round 1 tiles (arctic/experiments/llm_arm/round_1/cumulative: train 164 animal / 1,762 hard-neg / 984 water
  tiles, 539 boxes; val 32 animal tiles, 33 boxes, 358 hard-neg). Comet boem-arctic tag arm-D-llm-r1.
Result: COMPLETED in 1 h 17 min. Checkpoint /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_1/cumulative/checkpoints/arm-D-llm-r1_7fcade73.ckpt
  (+ .json history; Comet NOT logged: API key invalid). Pooled @0.65 IoU 0.3, e2bc547c before -> epoch 8, on cumulative LLM val (596 tiles, 33 boxes):
  recall 0.485 -> 0.455 (16 -> 15 TP), precision 0.109 -> 0.441; FP per val-negative tile 0.232 -> 0.034 (131 -> 19 FP / 564 tiles), flat from epoch 1.
  Gulf val recall 0.708 -> 0.754, precision 0.987 -> 0.981 (no forgetting). For comparison r0 ckpt on r1-only val (55691665): recall 0.40, FP/tile 0.211.
  Read: FP suppression transfers to the new error types; recall on LLM-labelled animals is flat (n=33, +-1 box is 3 points), so no evidence of
  gain or loss in recall yet. Human answer still needs LS 226.
Next: compare with round 0 (afecd4ee) on cumulative val, Arctic negatives, Gulf forgetting; with 55691665 for r0 on unseen r1 val. Real test = LS 226.

## 55691665 — 2026-12-14 — slurm/arctic_finetune_detector.sh --epochs 0 (arctic_score, arm-D round-0 ckpt on round-1 val) — SUBMITTED
Session: boem-d4
Why: [arctic] Score-only: round-0 checkpoint arm-D-llm_afecd4ee on round-1 val tiles (frames round 0 never saw). Tells how many of the LLM's round-1
  animals round 0 already finds, i.e. whether round 1 adds anything. Still LLM labels, not human; see LS 226 for the real answer.
Result: COMPLETED in 5 min. Round-0 ckpt on round-1 val (294 tiles, 30 LLM animal boxes), pooled @0.65 IoU 0.3: recall 0.40 (12/30), precision 0.18;
  FP per val-negative tile 0.211 (56 FP / 265 tiles) vs 0.013 on round 0's own val negatives. Gulf val recall 0.739, precision 0.980 (as before).
  So round 0's FP suppression did not carry over to round 1's frames (selected from its own >=0.65 boxes: whitecaps, glint, rock), and it misses
  60% of the new animals. Room for round 1 to add something; still LLM labels. Comet key invalid ("COMET ERROR ... API key invalid"), nothing logged to Comet.
Next: read the "before" line in ~/logs/arctic_ft_55691665.out.

## 55703715-55703739 — 2026-12-14 — slurm/arctic_detect.sh (arctic_det, arm-D round 2 detection, 23 held-in flights) — SUBMITTED
Session: boem-d4
Why: [arctic] Arm D round 2 (Ben 2026-12-14: "go ahead and run"). Detection-only pass of the round-1 checkpoint arm-D-llm-r1_7fcade73 over the 23
  held-in flights (same list as round 1, test flights excluded), floor 0.30, out arctic/experiments/llm_arm/round_2/predictions/<flight>.csv.
  Job -> flight map in round_2/jobs.txt. Times 3/6/12 h by frame count (round 1's 6 h KAMERA jobs needed continuations; the script resumes).
Result: (filled 2026-12-18 by boem-2b; boem-d4 is gone) PARTIAL. 55703715-30 (14 flights) COMPLETED 2026-12-14; 14 prediction CSVs in
  /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_2/predictions/. 55703731-39 (9 flights: fl104_R, NIKON 205/206/208/209/211)
  are still PENDING (JobHeldUser). The watcher that was meant to release them died during the HPC outage (2026-12-15..17), so they never ran.
  To resume: scontrol release 55703731,55703732,55703733,55703734,55703735,55703736,55703737,55703738,55703739.
  2026-12-18: released (see 55703731-55703739 RELEASED entry); 55703732/36/37 COMPLETED 10:49-11:13 (17 of 23 flights).
Next: select 300 new held-in frames with an r1 box >=0.65 (excluding round 0/1 frames), LLM-review in 3 passes, fine-tune r2 from e2bc547c on rounds 0-2.

## 55717840 — 2026-12-14 — slurm/arctic_finetune_detector.sh (arctic_ft, control-gulf-only) — SUBMITTED
Session: boem-d4
Why: [arctic] Ben doubts that LLM-labelled Arctic tiles raised Gulf val recall (0.708 -> 0.739 r0, -> 0.754 r1). Control: identical recipe, zero Arctic
  train tiles (header-only train.csv in arctic/experiments/llm_arm/control_gulf_only), so only the 2,000 Gulf replay tiles per epoch x 8 epochs.
  Leakage already checked: sampled Gulf val tiles share 0 tiles and 1/1,508 parent frames with train_max_empty_0_10.csv.
Result:
Result: (filled 2026-12-18 from ~/logs/arctic_ft_55717840.out) COMPLETED 40 min. Checkpoint control_gulf_only/checkpoints/control-gulf-only_ebe42613.ckpt.
  Gulf val (2,000 tiles, 3,105 GT), pooled @0.65 IoU 0.3, epoch 8: recall 0.722, precision 0.984 (e2bc547c 0.706 / 0.986; r1 0.752).
Next: if control Gulf recall ~0.75, the gain is extra Gulf training, not Arctic labels.

## 55717841 — 2026-12-14 — slurm/arctic_gulf_gate_sweep.sh (arctic_sweep: e2bc547c, r0, r1 on Gulf val) — SUBMITTED
Session: boem-d4
Why: [arctic] Same question: recall/precision at gates 0.3-0.9 and AP on the fixed 2,000-tile Gulf val sample, to tell a real gain from a score
  shift across the 0.65 gate. Out arctic/experiments/llm_arm/gulf_gate_sweep.csv.
Result:
Result: COMPLETED 5 min. /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/gulf_gate_sweep.csv. Recall@0.65: e2bc547c 0.706, r0 0.736, r1 0.752;
  AP 0.959 / 0.957 / 0.957 (flat). So the recall gain is a score shift across the 0.65 gate, not a better ranking.
Next: add the control checkpoint to the sweep when 55717840 finishes.

## 55718089 / 55718090 / 55718091 — 2026-12-14 — slurm/arctic_finetune_detector.sh (arctic_ft, Gulf-recall diagnosis arms) — SUBMITTED
Session: boem-d4
Why: [arctic] Ben: "get to the bottom" of why Arctic LLM fine-tuning raises Gulf val recall. 2x2-ish decomposition, all from e2bc547c, 8 epochs, same recipe:
  55718089 diag-arctic-only  = round 0+1 Arctic tiles, --gulf-per-epoch 0 (no Gulf replay)      -> effect of Arctic tiles alone
  55718090 diag-r1-seed2     = r1 exactly (Arctic + 2,000 Gulf/epoch), --seed 2                 -> run-to-run noise of r1 (seed 20261212 = 0.754)
  55718091 diag-gulf-only-seed2 = control (no Arctic, Gulf replay only), --seed 2               -> noise of control 55717840
  (control 55717840 = Gulf replay only, default seed.) Dirs arctic/experiments/llm_arm/{control_gulf_only,diag_*}; --seed added to the script.
  Held round-2 detection 55703731-39 (pending) so these start first at the 10-GPU cap; a watcher releases them once no diagnostic job is pending.
  When the 4 fine-tunes finish the watcher submits a second gate sweep over their checkpoints -> llm_arm/gulf_gate_sweep_diag.csv.
Result: (filled 2026-12-18 by boem-2b from ~/logs/arctic_ft_5571808{9,90,91}.out; all three COMPLETED 2026-12-14.) Gulf val, pooled @0.65 IoU 0.3, epoch 8:
  e2bc547c 0.706 | gulf-only 0.722 (seed2 0.730) | arctic-only 0.726 | r1 0.754 (seed2 0.741). Precision 0.981-0.984 throughout.
  Read: each ingredient alone gives ~+2 points, both together ~+4; seed noise ~1.3 points. Neither explanation wins alone, and the
  gate sweep shows AP is flat, so it is a score-calibration shift, not better detection. The watcher's second gate sweep over these
  checkpoints (gulf_gate_sweep_diag.csv) was NEVER submitted: the watcher died in the HPC outage. AP for the diag arms is still unknown.
Next: table Gulf recall@0.65 / AP for e2bc547c, r0, r1, r1-seed2, arctic-only, gulf-only x2. Arctic-only ~ e2bc547c or below and gulf-only ~ r1 => gain is Gulf replay.

## 55703731-55703739 — 2026-12-18 — RELEASED (scontrol release) after HPC outage
Session: boem-2b
Why: [arctic] The last 9 of the 23 flights in arm-D round-2 detection (see the 55703715-55703739 entry) stayed on JobHeldUser after the
  boem-d4 watcher died in the outage. Ben 2026-12-18: "restart those runs". The 4 GPUs were free within seconds; 5 jobs still queued for resources.
Result: all 9 COMPLETED 2026-12-18 (longest 55703731 fl104_R, 3 h 05 min). All 23 round_2/predictions/<flight>.csv exist, and each covers the same frames as
  its round-1 counterpart. Round-2 detection is complete.
Next: when all 23 predictions/<flight>.csv exist, select 300 new held-in frames with an r1 box >=0.65 for 3-pass LLM review, then fine-tune r2.

## 55884052 — 2026-12-18 — slurm/arctic_gulf_gate_sweep.sh (arctic_sweep: diagnostic checkpoints on Gulf val)
Session: boem-2b
Why: [arctic] The sweep the dead watcher never submitted. Gates 0.3-0.9 + AP on the fixed 2,000-tile Gulf val for all 7 checkpoints:
  e2bc547c, r0, r1, r1_seed2, arctic_only, gulf_only, gulf_only_seed2 -> /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/gulf_gate_sweep_diag.csv.
  Tests whether any arm raises AP, or whether all the recall@0.65 gains (0.706 -> 0.722-0.754) are a score shift across the gate.
Result: COMPLETED 2026-12-18 11:09. VALIDATION (Gulf val, fixed 2,000-tile sample, 3,105 GT), pooled, IoU 0.3, baseline e2bc547c (v1.1.0).
  CSV /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/gulf_gate_sweep_diag.csv.
  model            AP     recall@0.50 @0.65 @0.80  prec@0.65  median TP score
  e2bc547c (base)  0.959  0.836       0.706 0.472  0.986      0.793
  gulf_only        0.960  0.845       0.721 0.503  0.985      0.809
  gulf_only_seed2  0.959  0.852       0.729 0.504  0.983      0.809
  arctic_only      0.947  0.808       0.724 0.612  0.982      0.895
  r0               0.957  0.847       0.736 0.548  0.981      0.832
  r1               0.957  0.867       0.752 0.559  0.981      0.836
  r1_seed2         0.957  0.861       0.738 0.541  0.981      0.828
  Read: no arm ranks Gulf boxes better. AP of every arm with Gulf replay is 0.957-0.960, a tie with the baseline (seed-to-seed AP
  differences are <=0.001). The recall@0.65 gains are score inflation: Arctic tiles push the median TP score up (0.79 -> 0.83 with
  replay, 0.89 without), so more boxes clear the fixed gate, with precision dropping 0.986 -> 0.981. Arctic-only (no Gulf replay) is
  the one real change: AP -1.2 points (0.947), about 10x the seed noise, so it does forget Gulf without replay, while its
  recall@0.65 still looks better than the baseline's.
  Caveats: recall@0.65 seed noise is 0.8-1.4 points (gulf_only 0.721/0.729, r1 0.752/0.738), so the replay arms' recall@0.65
  differences are ties too. Single 2,000-tile sample with no bootstrap. These are Gulf numbers only and say nothing about Arctic accuracy (LS 226).
Next: stop treating Gulf recall@0.65 as evidence for arm D. Judge r2 on Arctic (LS 226 human labels) and on Gulf AP (forgetting
  check), not on Gulf recall at a fixed gate. Keep Gulf replay in every Arctic fine-tune.
Next: if AP is flat across all arms, the Gulf gain is calibration, and r2 should be judged on Arctic (LS 226) only.

## 55903877 / 55903878 — 2026-12-18 — slurm/arctic_finetune_detector.sh (arctic_ft, no-water arms) — SUBMITTED
Session: boem-a4
Why: [arctic] Ben 2026-12-18: rerun r1 and arctic-only with only the LLM-reviewed tiles. The 984 "water" tiles in round_1/cumulative/train.csv
  were never looked at (grid tiles with no proposal >=0.30, 1 per 2 hard negatives), so a missed animal there trains as background.
  Same recipe as 55691664 (r1) and 55718089 (arctic-only): from e2bc547c, 8 epochs, lr 0.002, pos x10, default seed; only change is the
  train.csv filter kind != water (164 animal tiles / 539 boxes + 1,762 hard negatives). val.csv unchanged (symlinked) so numbers compare.
  55903877 nowater-r1          = dir llm_arm/nowater_r1, + 2,000 Gulf tiles/epoch   (empty share per epoch 46% -> 36%)
  55903878 nowater-arctic-only = dir llm_arm/nowater_arctic_only, --gulf-per-epoch 0 (empty share per epoch 63% -> 52%)
  Empty share stays >90% of unique Arctic tiles, so this tests unchecked negatives, not the empty proportion.
Result: COMPLETED (55903877 1 h 14 min, 55903878 51 min). Checkpoints
  /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/nowater_r1/checkpoints/nowater-r1_97e5c556.ckpt
  /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/nowater_arctic_only/checkpoints/nowater-arctic-only_2fe4d208.ckpt
  From ~/logs/arctic_ft_5590387{7,8}.out, epoch 8, pooled @0.65, IoU 0.3, VALIDATION only. Arctic val = LLM-labelled cumulative val
  (596 tiles, 33 boxes, 564 empty; not human, not LS 226). Gulf val = fixed 2,000-tile sample, 3,105 GT. Baseline e2bc547c (epoch 0).
  run                  Arctic TP/33  Arctic prec  FP/empty Arctic tile  Gulf recall@0.65  Gulf prec@0.65
  e2bc547c (epoch 0)   16            0.109        0.232                 0.708             0.987
  r1 (55691664)        15            0.441        0.034                 0.754             0.981
  nowater_r1           14            0.438        0.030                 0.751             0.980
  arctic_only (55718089) 14          0.560        0.020                 0.726             0.981
  nowater_arctic_only  14            0.452        0.028                 0.722             0.981
  Read: dropping the 984 unchecked water tiles changes nothing measurable. Gulf recall@0.65 within 0.4 points (seed noise ~1 point);
  Arctic TP differs by <=1 of 33 (one box = 3 points: noise); FP per empty tile 0.020-0.034 is 11-19 FP on 564 tiles, also within noise.
  Every fine-tune cuts Arctic empty-tile FPs ~7x and loses 1-2 of 16 LLM-labelled animals the baseline found.
  Caveats: one seed each; Arctic val labels are LLM, not human; Gulf recall@0.65 is not evidence of better detection (see 55884052, it is
  score inflation). Gulf AP and matched-precision recall wait for sweep 55903885.
Next: Gulf gate sweep 55903885 (afterok both) -> /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/gulf_gate_sweep_nowater.csv
  (e2bc547c, r1, arctic_only rescored alongside nowater_r1, nowater_arctic_only). Compare with r1 / arctic_only on Gulf AP, Gulf recall at matched precision
  (not recall@0.65), and FP per Arctic val-negative tile. Seed noise ~1 point recall, <=0.001 AP.

## 55958741 — 2026-12-18 — slurm/arctic_finetune_detector.sh (arctic_ft, arm-D-llm round 2) — SUBMITTED
Session: boem-49
Why: [arctic] Arm D round 2 (Ben 2026-12-14 "go", resumed after the outage 2026-12-18). 300 frames drawn at random (seed 20261218) from held-in frames
  with an r1 (arm-D-llm-r1_7fcade73) box >=0.65, excluding round 0/1 frames and the test flights; all 1,073 r1 boxes >=0.30 in them LLM-reviewed in
  3 passes (session boem-49): 465 Animal (221 Aves incl. a 73-goose tundra flock, 117 Phocidae, 90 beluga, 37 Mammalia), 362 FalsePositive, 246 Uncertain.
  A 52-candidate "flock" on fl101_L turned out to be brash ice; all set Uncertain (dropped), not FP. Tiles: train 218 animal / 187 hard-neg / 241 water
  (368 boxes), val 90 / 98 / 92 (96 boxes). Same recipe as r1 55691664: init e2bc547c, 8 epochs, data = rounds 0-2
  (/blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_2/cumulative: train 907 boxes, val 129 boxes). Comet tag arm-D-llm-r2 (key invalid, expect no Comet log).
  NOTE val grew 33 -> 129 boxes, so compare r2 with 55958742 (r1 ckpt on this val), not with r1's own numbers.
Result: COMPLETED 2026-12-18 23:12 (1 h 55 min). Checkpoint /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_2/cumulative/checkpoints/arm-D-llm-r2_a2b07379.ckpt
  (+ .json history; numbers from ~/logs/arctic_ft_55958741.out, no score CSV, no Comet). VALIDATION only, LLM-labelled rounds 0-2 val
  (129 boxes, 876 tiles, 754 empty), pooled @0.65, IoU 0.3:
    model               recall        precision  FP/empty tile  Gulf recall@0.65 / prec
    e2bc547c (epoch 0)  0.442 (57)    0.273      0.199          0.708 / 0.987
    r1 (55958742)       0.566 (73)    0.598      0.064          0.754 / 0.981
    r2 epoch 8          0.705 (91)    0.740      0.042          0.754 / 0.978
  Arctic val recall plateaus from epoch 2 (0.65-0.71 across epochs 2-8, +-1 box = 0.8 points).
  Caveats: labels are Claude's, not human (gains may be fitting the reviewer: the distillation-vs-overfitting question needs LS 226).
  Val frames are disjoint from train frames (0 shared) but every val flight is also a train flight (18/18), so this is in-distribution.
  96 of the 129 val boxes come from round-2 frames that were SELECTED from r1's own >=0.65 boxes, which favours r1's recall here, not r2's.
  Single seed (r1 seed noise on Gulf ~1.3 points; Arctic seed noise unmeasured). Gulf recall@0.65 is score inflation (55884052), not evidence.
Next: Gulf AP for r2 via slurm/arctic_gulf_gate_sweep.sh (not yet submitted). Score e2bc547c / r1 / r2 on LS 226 once it has positives (3 animal frames now).

## 55958742 — 2026-12-18 — slurm/arctic_finetune_detector.sh --epochs 0 (arctic_score, r1 ckpt on rounds 0-2 val) — SUBMITTED
Session: boem-49
Why: [arctic] Score-only baseline for 55958741: arm-D-llm-r1_7fcade73 on round_2/cumulative val (129 LLM boxes; 96 from round-2 frames r1 never trained on).
Result: COMPLETED 2026-12-18 21:24 (6 min). r1 (arm-D-llm-r1_7fcade73) on rounds 0-2 val, pooled @0.65 IoU 0.3: recall 0.566 (73/129), precision 0.598,
  FP per empty tile 0.064 (48/754); Gulf recall 0.754, precision 0.981. Log ~/logs/arctic_ft_55958742.out. Table in the 55958741 entry.
Next: none; baseline for 55958741.

## 56034428 — 2026-12-19 — slurm/arctic_detect.sh (arctic_det, r2 sample for visual check) — SUBMITTED
Session: boem-16
Why: [arctic] Ben asked to see a sample of r2 (arm-D-llm-r2_a2b07379) predictions with score >0.9. No r2 full-frame predictions existed. 108 frames
  (<=5 per flight, seed 20261219) from held-in flights with an r1 box >=0.65, excluding all 900 rounds 0-2 train/val source frames. Frames are r1-selected,
  so this shows what r2 says on likely-animal frames, not a random sample. Out /blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm/round_2/r2_sample/r2_sample.csv.
Result: COMPLETED 2026-12-19 (minutes). 99/108 frames have a box >=0.30; 76 boxes >0.9 in 51 frames (r2_above_0.9.csv + 3 contact sheets
  r2_above_0.9_sheet{1,2,3}.jpg in the same dir). By eye (Claude, not human): most are belugas, seals on ice, walrus on sand, swimming birds;
  likely FPs include 2 dark tundra ponds (NIKON_205, 0.988/0.969, same object in 2 frames), a faint shadow on ice (fl104_L 0.977) and small
  dark blobs in black water (fl104_L/C ~0.91-0.94). In bird flocks r2 boxes one bird >0.9 and not its neighbours.
  Ben 2026-12-19 (viewing artifact https://claude.ai/artifact/FzQsmyuyb3awzo2MyeSTsH): "many, if not most" of the >0.9 boxes are ice that looks
  like animals. Claude's by-eye read above overcalled animals, and the arm-D training labels came from the same kind of Claude review, so the
  ice-as-animal error is likely baked into rounds 0-2 labels too.
Next: Ben to return to this shortly. Human labels on LS 226 still needed to settle r2 precision.

## 56037158 + 56037159 — 2026-12-19 — arm E (random empties): tiling (sbatch --wrap, CPU) + slurm/arctic_finetune_detector.sh (arctic_ft, arm-E-empty) — SUBMITTED
Session: boem-16
Why: [arctic] Ben 2026-12-19, after judging most r2 >0.9 boxes to be ice: keep an automated role, but without LLM labels. Arm E = start from the
  marine detector e2bc547c and fine-tune on Arctic tiles drawn at random and labelled empty with no review (animals are rare, so a random tile is almost
  surely empty), plus the usual Gulf replay. Question: does this cut ice false positives without cutting recall? Judged on LS 226 (human, test flights).
  56037158: scripts/arctic_empty_arm.py (branch arctic-bowhead) draws 2,500 frames uniformly from the 106,826 held-in frames (test flights excluded,
  seed 20261219), one random 1000 px grid tile each: 2,000 train / 500 val, all empty. Out /blue/ewhite/b.weinstein/BOEM/arctic/experiments/empty_arm/round_0.
  56037159 (afterok): same recipe as arm D r2 (init e2bc547c, 8 epochs, lr 0.002, 2,000 Gulf tiles/epoch, default seed); --pos-repeat moot (no positives).
  Its Arctic val is FP per random empty tile only, not recall; Gulf val is the forgetting check.
Result: COMPLETED 2026-12-19. 56037158 tiling 48 min (2,000/500 tiles over all 23 held-in flights). 56037159 fine-tune 55 min, checkpoint
  /blue/ewhite/b.weinstein/BOEM/arctic/experiments/empty_arm/round_0/checkpoints/arm-E-empty_c30c8ef2.ckpt (no Comet: key invalid).
  VALIDATION, pooled @0.65 IoU 0.3: e2bc547c (epoch 0) -> arm E epoch 8: FP per random empty Arctic tile 0.004 (2/500) -> 0.002 (1/500);
  Gulf recall 0.708 -> 0.736, precision 0.987 -> 0.983 (Gulf-replay score inflation, as in 55884052, not evidence).
  KEY: the base model already makes almost no FPs on random tiles (2/500), so random empties carry almost no training signal. The ice FPs
  (arm D: 0.167-0.232 FP per hard-neg tile) sit in the rare ice-heavy tiles that uniform sampling seldom draws. Expect arm E ~= e2bc547c on LS 226.
Next: score e2bc547c, arm-D r2 and arm E on the labelled LS 226 frames (recall + FP/frame, per camera group). Pull LS 226 only with lead_time code.
  LS 226 live 2026-12-19 (read-only): 514/1,500 labelled, only 5 frames with boxes (280 boxes, so flocks dominate). FP per empty frame (509) will be
  solid; recall rests on 5 frames, so it can show a large loss but not a small one.

## 56154694-56154703 — 2026-12-20 — Arctic human arms A/B/C round 0 (partial labels) + LS 226 scoring of all arms — COMPLETED (detection rerun as 56162960-65)
Session: boem-24
Why: [arctic] Ben 2026-12-20: don't wait for 50 frames per arm; train now on what LS 227 has (A 20/50, B 32/50, C 28/50 labelled)
  and get the first LS 226 scores for every arm, to see how far false positives and the number of kept (flagged) frames drop.
  Snapshot (no tasks deleted, annotation ongoing): arctic_experiments/ls_snapshots/ls22{6,7}_20261220_130947.json (branch arctic-bowhead a728018).
  Labels: scripts/arctic_arms_labels.py -> arctic/experiments/arms/round_0/<arm>/labels.csv (+ timing.csv with lead_time). Human Object = Animal;
  zero-shot proposals >= 0.30 with no human match (IoU < 0.1) = FalsePositive. A: 2 animals / 322 FP; B: 3 / 324; C: 0 / 342. Only 5 animal boxes in all.
  56154694 tiling (CPU, scripts/arctic_llm_arm_tiles.py per arm dir). 56154695/97/99 fine-tune A/B/C (slurm/arctic_finetune_detector.sh,
  tags arm-{A,B,C}-human-r0; same recipe as arm D r2 / arm E: init e2bc547c, 8 epochs, lr 0.002, 2,000 Gulf tiles/epoch).
  56154696/98/00 detect A/B/C on the 514 labelled LS 226 frames; 56154701 arm-D r2, 56154702 arm E (scripts/arctic_detect.py, floor 0.30).
  e2bc547c baseline = zero-shot caches on the test flights (same detector call). 56154703 scores all six (scripts/arctic_score_test.py):
  pooled TP/GT IoU 0.3 at gates 0.30/0.50/0.65 per camera group, FP per frame, share of empty frames still flagged.
  Out /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/test_ls226/ls226_20261220_scores.csv.
  Baseline already computed (CPU, smoke.csv), e2bc547c @0.65: recall 9/280 (KAMERA 9/15; Nikon flock 0/265, ~15 px birds, one box in the frame),
  FP/frame 1.28, empty frames flagged 38.5% (KAMERA center 42.7%, oblique 48.1%, Nikon 13.3%).
Next: compare FP/frame and flagged_empty per arm vs e2bc547c, with KAMERA recall (15 GT) as the guard. Recall rests on 4 KAMERA frames and one
  Nikon flock, so it can show only a large loss. Then decide the screening model for Phase 5 (held-in full pass needed before any deletion).
Result: COMPLETED 2026-12-20. Tiling 56154694 8 min; fine-tunes 56154695/97/99 35-45 min, ckpts arms/round_0/<arm>/checkpoints/arm-{A,B,C}-human-r0_
  {f1b8ef42,f7569be2,bd4acdc8}.ckpt. Tiles (animal/hard-neg/water): A 2/228/110, B 1/225/123 (B's only animal frame hashed to val, so B trained on
  no animals), C 0/234/115. Gulf val @0.65 (forgetting): 0.708 -> 0.720-0.724, precision 0.985-0.986 (replay inflation; no forgetting).
  Detection 56154696/98/00/01/02 FAILED in <1 min (my bug: frames CSV had basenames in image_path; fixed eaa8d12), rerun 56162960-64 (17 min each),
  score 56162965. Scores: /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/test_ls226/ls226_20261220_scores.csv.
  ZERO-SHOT-STYLE HUMAN TEST (LS 226, 514 frames, 509 empty, 5 with animals, 280 GT), pooled IoU 0.3, gate 0.65:
    model        TP/280  FP/frame  empty frames flagged  positive frames kept
    e2bc547c       9      1.280        38.5%               4/5
    arm D r2       7      0.181        14.5%               3/5
    arm E          7      0.130         7.7%               3/5
    arm A r0       4      0.029         2.6%               3/5
    arm B r0       7      0.189        10.4%               3/5
    arm C r0       5      0.146         8.3%               3/5
  The 265-bird Nikon flock (~15 px) is 0 TP for every model at every gate, so box recall = KAMERA only (15 GT in 4 frames). Every fine-tune
  loses one KAMERA animal frame: A/B/C/E drop fl102_C 230542 (1 animal, base 0.77); D drops fl102_C 201350 instead. At gate 0.30 the
  picture is the same (A flags 9.2% of empties, base 74.9%).
  Read: all arms cut ice FPs 7-44x. Arm A (20 frames of top-confidence ice, 2 animals) is the strongest screen: deletes 97% of empty
  frames vs 62% for the base, at the same frame recall as the other arms, but finds fewer boxes (4 vs 7). My 12-19 forecast that arm E
  would ~= e2bc547c on LS 226 was wrong: random empties cut flagged empties 38.5% -> 7.7%. Recall rests on 4 frames: one frame = 25 points.
Next: before any deletion, look at fl102_C 230542 (what every fine-tune loses) and decide whether a 1-in-4 frame loss is acceptable;
  get more positive test frames (LS 226 is 986 frames from done). Then a held-in screening pass with the chosen model (arm A or a
  merged human-arm model). Continue arms A-C to 50 frames as labels arrive (same scripts; re-snapshot, rebuild labels, retrain).

## 56165775-56165781 — 2026-12-20 — Arctic arms A/B/C round 0, frozen backbone (FPN + heads only) + LS 226 scoring — COMPLETED
Session: boem-24
Why: [arctic] Ben 2026-12-20: how much does freezing matter? Rounds 56154695/97/99 were full fine-tunes (all ~320M params incl. the
  DINOv3 ViT-L backbone, 303M). Same data, recipe and seed, plus --freeze-backbone (branch arctic-bowhead 75a43a1): backbone.model frozen,
  FPN + heads (~16.7M) trained. Question: does ice suppression hold while the lost KAMERA animal frame (fl102_C 230542) comes back?
  56165775/77/79 fine-tune (tags arm-{A,B,C}-human-r0-frozen); 56165776/78/80 detect on the 514 labelled LS 226 frames; 56165781 scores
  all nine models -> /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/test_ls226/ls226_20261220_scores_frozen.csv.
Next: compare frozen vs full per arm on FP/frame, flagged empties and positive frames kept (gate 0.65 and 0.30).
Result: COMPLETED 2026-12-20. Fine-tunes 29-34 min (16,687,661 trainable params), detect 17 min each, score 22 s.
  ckpts arms/round_0/<arm>/checkpoints/arm-{A,B,C}-human-r0-frozen_*.ckpt. Scores ls226_20261220_scores_frozen.csv (all nine models).
  LS 226 (human; 509 empty frames; "frames kept" = of the 4 KAMERA animal frames, flock excluded), IoU 0.3:
    gate 0.65  full A/B/C:   TP 4/7/5   FP/frame 0.029/0.189/0.146  empties flagged 2.6/10.4/8.3%   frames 3/3/3
               frozen A/B/C: TP 5/5/5   FP/frame 0.128/0.387/0.233  empties flagged 9.8/21.6/13.9%  frames 2/3/2
    gate 0.30  full A/B/C:   TP 7/10/10 empties flagged 9.2/30.3/20.0%  frames 3/3/3
               frozen A/B/C: TP 10/12/7 empties flagged 44.0/56.0/47.3% frames 4/4/3
    reference e2bc547c: 0.65 -> TP 9, 38.5%, 4/4; 0.30 -> TP 12, 74.9%, 4/4. arm D r2 @0.30 -> 21.2%, 4/4.
  Gulf val @0.65 (validation): frozen recall 0.627/0.677/0.678, precision 0.991-0.993 (full: 0.720-0.724 / 0.985) -> frozen heads
  deflate scores; AP not measured, so not evidence of forgetting.
  Read: freezing does not help at the 0.65 gate: less ice suppression (2-4x more flagged empties than full) and no animal frame back.
  It is a milder shift of the same kind; at 0.30 the frozen arms keep all 4 animal frames but flag 44-56% of empties. Best "lose no
  animal frame" point so far is arm D r2 @0.30 (79% of empties deletable); best deletion is full arm A @0.65 (97%, loses 1 of 4 frames).
  Caveats: one seed; frozen arms used the full fine-tune's lr 0.002 (head-only often wants more); recall rests on 4 frames.
Next: keep full fine-tuning for these arms. Grow positives (LS 226 + re-check the 14 arm-A "FP" frames, several look like animals,
  see artifact RTa9yFpq2DFv619d7WpAjh) before choosing a deletion screen.

## 56484600 — 2026-12-22 — Josephson/scripts/submit_predict.sh array 0 (hpg-b200, 1 GPU, 128GB, 24h) — SUBMITTED
Session: boem-00
Why: Beth Josephson (NOAA NEFSC) shared two Google Drive folders on 2026-12-15; Ben wants the production detector (arm 3
e2bc547c/epoch14, floor 0.65) + flat classifier + H-CAST run on them and a plain-language PDF for her.
Data, pulled with rclone into /blue/ewhite/b.weinstein/BOEM/Josephson/:
  gray_seal_2026_fl003_center/ — 2026 gray seal survey, flight fl003, center camera: 688 rgb.jpg (+689 ir.tif, 689 meta.json).
  kamera_narw_2026/ — KAMERA belly camera, opportunistic frames from right whale flight fl022 (2026-09-12): 1,526 rgb.jpg in
  left_view only (12768x9564 Phase One iXM-GS120, ~300 m), meta.json for all three views. Array task 1 (KAMERA) submitted once its download finishes.
Script: copy of scripts/predict_new_camera.py with the per-image overlay loop removed (CPU-only, would idle the GPU); detector
  run down to 0.30, `in_pipeline` = score >= 0.65. No metadata lookup (zero-filled), no LS/Comet/cache writes.
Output: /blue/ewhite/b.weinstein/BOEM/Josephson/predictions/{gray_seal,kamera_narw}/predictions.csv
Caveat: seals hauled out on rocks/land are out of distribution (training is mostly open-water birds/mammals).
Next: check logs, then build the PDF report (overlays drawn on CPU).
Result (56484600), checked 2026-12-22: FAILED 50s — ModuleNotFoundError deepforest.models.dinov3; .venv-classification lacks the
  #1473 DeepForest pin. Resubmitted both tasks on .venv as 56494787.

## 56486543 — 2026-12-22 — Josephson/scripts/submit_predict.sh array 1 (hpg-b200, 1 GPU, 128GB, 24h) — SUBMITTED
Session: boem-00
Why: KAMERA half of 56484600 (see that entry): 1,526 left_view rgb.jpg from right whale flight fl022, 2026-09-12.
Output: /blue/ewhite/b.weinstein/BOEM/Josephson/predictions/kamera_narw/predictions.csv
Result (56486543): cancelled while pending (same venv bug); resubmitted as 56494787_1.
Next: check logs; build report with Josephson/scripts/build_report.py.

## 56494787 — 2026-12-22 — Josephson/scripts/submit_predict.sh array 0-1 on .venv (hpg-b200, 1 GPU, 128GB, 24h) — SUBMITTED
Session: boem-00
Why: rerun of 56484600 (seal) + 56486543 (KAMERA) after the venv fix; see 56484600 for data and script.
Next: check logs; build report with Josephson/scripts/build_report.py.
Result (56494787_1, KAMERA), checked 2026-12-22: COMPLETED 1h09m, exit 0:0, no Traceback. 1,526 frames; 1,498 boxes >= 0.30,
  276 >= 0.65. Score quantiles 0.1/0.5/0.9/max = 0.32/0.44/0.75/0.98. Top labels >= 0.65: Ardea alba 50, Chelonioidea sp 36,
  Morus bassanus 31, Megaptera novaeangliae 28, Branta canadensis 23, Halichoerus grypus 20, Phalacrocorax auritus 14.
  Great egret / Canada goose off New England in September are implausible (known egret attractor); not yet eyeballed.
Result (56494787_0): cancelled ~3 min in — _collect_images also globs *.tif, so 689 IR frames were in the seal pool (1,377
  images). Rerun on symlink dir /blue/ewhite/b.weinstein/BOEM/Josephson/gray_seal_rgb_only (688 rgb.jpg) as 56495251_0. Task 1 (KAMERA, 1,526) continues.

## 56495251 — 2026-12-22 — Josephson/scripts/submit_predict.sh array 0 (seal, RGB only, .venv) — SUBMITTED
Session: boem-00
Why: rerun of the seal task without IR tifs; see 56484600 / 56494787.
Next: check logs; build report with Josephson/scripts/build_report.py.
Result (56495251_0): cancelled at 1h53m. Stuck ~40 min at 0% GPU in H-CAST: hierarchical.InferenceCropDataset.__getitem__
  re-decodes the full frame for EVERY box (4 workers at 100% CPU), and seal frames have many boxes -> idle-GPU watchdog risk.
  Pre-existing inefficiency, worth fixing (group crops by image). Rerun with H-CAST off (--no-hcast) as 56507350_0; the report uses
  only the flat classifier label.

## 56507350 — 2026-12-22 — Josephson/scripts/submit_predict.sh array 0 (seal, RGB only, --no-hcast) — SUBMITTED
Session: boem-00
Why: rerun of 56495251 without H-CAST; see 56484600.
Next: check logs; build report with Josephson/scripts/build_report.py.
Result (56507350_0): cancelled while pending — hpg-b200 queue estimated start 2026-12-24 09:00. Moved to hpg-rtx6000 (64GB, 8h) as 56527671_0.

## 56527671 — 2026-12-22 — Josephson/scripts/submit_predict.sh array 0 (seal, RGB only, --no-hcast, hpg-rtx6000 64GB 8h) — SUBMITTED
Session: boem-00
Why: same as 56507350, on the partition that starts first (est. 2026-12-23 10:09). See 56484600.
Next: check logs; eyeball seal boxes per score band; finish report (Josephson/scripts/build_report.py, cut 0.40, species in appendix).
Result (56527671_0), checked 2026-12-23: COMPLETED 1h31m (started at once on hpg-rtx6000), exit 0:0, no Traceback. 688 frames;
  boxes >=0.30/0.40/0.50/0.65/0.80 = 12,318 / 7,745 / 5,278 / 3,214 / 1,498. Eyeball of 30 random boxes per band:
  >=0.65 ~3/4 real (hauled-out gray seals incl. white pups, a few birds on water); 0.50-0.65 ~1/2 real; 0.40-0.50 ~1/10 real
  (snow patches and white rocks look like pups); 0.30-0.40 almost none. So 0.40 roughly doubles the seal-set count with snow FPs.

## 56602182-56602194 — 2026-12-23 — Arctic human arms A/B/C round 0 COMPLETE (50 frames each) + LS 226 rescoring of all models (681 frames)
Session: boem-91
Why: [arctic] LS 227 round 0 finished (150/150 frames; pull 2026-12-23, manifest /blue/ewhite/b.weinstein/BOEM/arctic/annotations/pulls/20261223_095746.json,
  backup arctic-bowhead 15ab0f5, raw JSON arctic_experiments/ls_snapshots/ls22{6,7}_20261223_095746.json). 12-20 arms trained on 20/32/28 frames.
  Labels (scripts/arctic_arms_labels.py on merged snapshot /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/round_0/ls227_merged_20261223.json):
  A 489 animals / 428 FP (30 new A frames include a big tern flock: 349 Sterna paradisaea + 92 Aves in the pull), B 3 / 415, C 2 / 615.
  12-20 partial labels/tiles moved to arms/round_0/partial_20261220/<arm>/ (their checkpoints stay in <arm>/checkpoints/).
  56602182 tiling (CPU); 56602183/85/87 fine-tune A/B/C (slurm/arctic_finetune_detector.sh, tags arm-{A,B,C}-human-r0-n50, same recipe as 12-20);
  56602184/86/88 detect n50 models on LS 226. 56602189-93: 12-20 partial A/B/C, arm D r2, arm E on the 167 new LS 226 frames only (resume from
  ls226_20261220.csv copies). Baseline e2bc547c from zero-shot caches: test_ls226/det_e2bc547c_cache_20261223.csv (identical to the 12-20 file on the 514 shared frames).
  56602194 scores all nine models on merged LS 226 (/blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/test_ls226/ls226_merged_20261223.json:
  681 frames, 6 with animals, 283 boxes; the 167 new frames add one 3-beluga frame) -> test_ls226/ls226_20261223_scores.csv.
Next: compare n50 vs partial per arm (FP/frame, flagged empties, KAMERA frames kept); recall still rests on ~5 KAMERA frames.
Result: COMPLETED 2026-12-23 11:29. Tiling 15 min; fine-tunes 40-47 min; detect n50 23 min, older models on 167 new frames 7 min; score 25 s.
  ckpts arms/round_0/<arm>/checkpoints/arm-{A,B,C}-human-r0-n50_*.ckpt. Scores test_ls226/ls226_20261223_scores.csv.
  ZERO-SHOT-STYLE HUMAN TEST, LS 226 681 frames (675 empty; 283 GT: 18 KAMERA in 5 frames + 265-bird Nikon flock that no model finds), IoU 0.3.
  "KAMERA frames" = of the 5 KAMERA animal frames, those with >= 1 TP (computed separately from the det CSVs, not in the score CSV).
                      gate 0.65                                   gate 0.30
    model          TP  FP/frame  empties flagged  KAMERA frames   TP  FP/frame  empties flagged  KAMERA frames
    e2bc547c       11   1.253        39.1%            5/5          14   7.783        78.7%            5/5
    arm D r2        9   0.176        14.2%            4/5          12   0.436        21.2%            5/5
    arm E           9   0.125         7.4%            4/5          12   0.615        21.3%            4/5
    A partial       6   0.032         3.0%            3/5           9   0.273        11.0%            4/5
    A n50           9   0.048         3.9%            4/5          11   0.345        14.4%            4/5
    B partial       9   0.182        10.8%            3/5          12   1.041        32.7%            4/5
    B n50           8   0.141         8.9%            3/5          12   0.941        30.4%            4/5
    C partial       7   0.128         7.3%            3/5          12   0.836        23.4%            4/5
    C n50           7   0.063         4.0%            3/5          11   0.408        13.3%            4/5
  Read: completing round 0 helped A most (its last 30 frames held a tern flock: 2 -> 489 animal boxes): +3 TP and the 4-animal frame
  fl102_C 201350 back at 0.65, for +0.9 points of flagged empties. A n50 @0.65 is now the best screen: 96% of empty frames deletable
  at 4/5 KAMERA frames, same frame recall as arm E (93% deletable) and D r2 (86%). C n50 halves C's FPs at equal recall; B barely
  moves (its only animal frame is in val, so B trained on no animals). Every fine-tune still misses fl102_C 230542 (1 animal, base 0.77).
  Caveats: one seed each; recall rests on 5 KAMERA frames (one frame = 20 points) and the Nikon flock is 0 TP for every model.

## 56602434-56602479 + 56602586/87 — 2026-12-23 — Arctic arms round 1 selection: A and C n50 detectors over all held-in flights
Session: boem-91
Why: [arctic] Round 1 picks frames with each arm's own round-0 model (Ben 2026-12-23: all 106,826 held-in frames, not a subsample; pre-fill from
  each arm's own model at >= 0.65). 56602434-56 arm A, 56602457-79 arm C: scripts/arctic_detect.py --flight, one job per held-in flight (23 each),
  afterok on the A / C fine-tune -> /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/round_1/heldin_det/<arm>/<flight>.csv.
  56602586 (CPU) scripts/arctic_arms.py --round 1 (arctic-bowhead 1e665d1) -> arms/round_1/selection.csv + B_random_frames.csv;
  56602587 B n50 detector on B's 50 frames (pre-fill only).
Next: check the selection (A should no longer be top-confidence ice), then `arctic_arms.py --round 1 --upload` to LS 227.
Status 2026-12-23 23:50 UTC: BLOCKED, ewhite /blue group quota full (58T/58T; was 51.7T on 12-22; b.weinstein 26.36T, rest other members).
  13 of 46 COMPLETED; 56602441/42/43/46/47 (A: fl103_C/L/R, fl104_C/L) FAILED 4-6 h in with OSError 122 Disk quota exceeded (~16:00-17:22 UTC).
  Their partial CSVs are clean (whole 200-frame chunks: fl103_C 7600/9646, fl103_L 7600/9645, fl103_R 9600/9646, fl104_C 8600/10092,
  fl104_L 6400/10092) and resume. All 35 pending Arctic jobs HELD (scontrol hold): 56602451-79, 56602586/87, 56605456-59.
  56602586 (afterok) can never run now: on release, resubmit the 5 A flights, cancel 56602586/87 and resubmit select + B chain.
  56605455 union control COMPLETED (56 min); its LS 226 detect 56605457 held.

Result 2026-12-24 16:55 UTC: arm C pass 56602457-79 all COMPLETED; select 56725401 + B pre-fill 56725402 COMPLETED.
  /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/round_1/selection.csv (committed arctic-bowhead b683221 as arctic_experiments/round_1_selection.csv).
  A: 50 frames, 46 from fl103 C/L/R (round 0's tern-flock flight), max 0.988-1.000, 263 boxes >= 0.65 (median 25 px, up to 68 per frame).
  C: 50 frames over 16 dirs, median max 0.51, 69 boxes. B: 50 frames over 18 dirs, 14 boxes from B's own model.
  Uploaded to LS 227 with `arctic_arms.py --round 1 --upload`: verified live, 150 new unique tasks (50/arm), pre-fill per box
  model_version round_0/<arm>; LS 227 now 220 tasks (the 70 round-0 tasks pulled 12-23 are still on the server, not deleted).
  All 150 frames exist on disk and are now exempt from Phase 5 (exempt() reads round_*/selection.csv); boem-95 told to re-run the held-in manifest.

## 56605455-56605459 — 2026-12-23 — Arctic union A+B+C control + joint full-Gulf + Arctic reference run, LS 226 scoring
Session: boem-91
Why: [arctic] Ben 2026-12-23: try all the old (Gulf) imagery plus the new Arctic labels. Today's arm recipe (8 epochs from e2bc547c, lr 0.002,
  2,000 random Gulf tiles/epoch, Arctic positives x10) sees ~7% of the 240,635 Gulf training tiles; Arctic is 12-42% of each epoch.
  Data: /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/round_0/union_ABC (all three human arms' round-0 tiles, symlinked):
  train 1,422 tiles (101 with animals, 826 boxes), val 249 (2 with animals, 4 boxes).
  56605455 union control: same recipe as the arms (tag union-ABC-r0), separates "more Arctic labels" from "more Gulf".
  56605456 joint (tag joint-gulf-ABC-r0, arctic-bowhead 8372532): --gulf-per-epoch -1 (all 240,635 Gulf tiles) --arctic-share 0.25
  (80,212 Arctic draws per epoch, with replacement, ~56x per tile) --epochs 3, from e2bc547c; checkpoint saved every epoch;
  48 h, afterany on the round-1 held-in detection (56602434-79) so it does not delay the round-1 upload. Est. ~21 h at ~0.08 s/tile.
  56605457/58 detect on the 681 LS 226 frames; 56605459 scores e2bc547c, the three n50 arms, union and joint ->
  /blue/ewhite/b.weinstein/BOEM/arctic/experiments/arms/test_ls226/ls226_20261223_scores_union_joint.csv.
Next: judge joint by Gulf AP (not recall@0.65: replay alone shifts scores, 55717840) and LS 226 flagged empties / KAMERA frames kept.
  Heavy oversampling of 1,422 tiles may overfit; compare per-epoch history in the checkpoint .json.
Result (56605455 union control): COMPLETED 2026-12-23 11:34 (56 min). ckpt arms/round_0/union_ABC/checkpoints/union-ABC-r0_24e58be3.ckpt.
  VALIDATION (union val, 249 tiles, only 4 GT), pooled @0.65 IoU 0.3, epoch 0 -> 8: FP per empty Arctic tile 0.113 -> 0.000, recall 1/4 -> 1/4;
  Gulf val recall 0.708 -> 0.744, precision 0.987 -> 0.981 (replay score shift, not evidence; AP not measured).
  LS 226 test detect 56605457 + score 56605459 and joint 56605456/58 HELD since 2026-12-23 23:50 (quota); joint needs checkpoint space (~1.3 GB).

## 56668556-56669260 — 2026-12-24 — Arctic Phase 5 screen: arm A n50 over every Arctic frame (incl. new KAMERA fl105-fl113) + screen table
Session: boem-91
Why: [arctic] Ben 2026-12-24 (after deleting BOEM/Josephson; quota 57.91/58 T): get what the empty-frame analysis needs. Screening model =
  arm-A-human-r0-n50 (best LS 226 screen: 3.9% of empties flagged @0.65, 4/5 KAMERA animal frames). Its held-in pass is the round-1 A pass.
  56602451-56 released; 56668556/58-61 resume the 5 A flights that died of quota (fl103 C/L/R, fl104 C/L); 56668562-69 the 8 test flights
  (-> experiments/screen_armA_n50/test_flights; the 1,500 test-sample frames stay exempt, the rest are screened).
  NEW: KAMERA fl105-fl113 imagery (175,919 KAMERA jpg on disk vs 83,500 in the 12-12 manifest; arrived after the 12-12 survey) was never in
  the manifest. 56668683 re-ran scripts/arctic_manifest.py (old manifest kept as arctic/manifest_20261212_fl101-104.csv): 226,628 frames,
  5.68 TB RGB (KAMERA 175,919 / 4.45 TB, Nikon 50,709 / 1.23 TB); 24 new KAMERA flight dirs (fl110 has no imagery). No zero-shot pass on them.
  56669197-56669232 arm A over the 24 new dirs -> experiments/screen_armA_n50/new_flights.
  56669260 (afterok all 43) scripts/arctic_empty_screen.py (arctic-bowhead b63d353) -> experiments/screen_armA_n50/screen_table_56669260.txt:
  per camera x gate (0.30/0.40/0.50/0.65) frames flagged, exempt (test sample, arm selections, arm D, arm E), deletable frames + TB. Deletes nothing.
  Delivery has NO IR .tif any more (0 found); each KAMERA frame = rgb.jpg + few-KB meta.json (kept).
  56602586/87 (round-1 select + B pre-fill) CANCELLED: afterok on the failed flights could never run. Resubmit after the C pass (still held).
Caveats found: arm A has NO box >= 0.30 on the LS 226 Nikon flock frame (KBB_0372, 265 birds; e2bc547c max 0.46), so a screen with arm A
  deletes the only Nikon test frame with animals at any gate. Round-1 frames must be drawn before deletion (B random from all frames).
Next: read the table; Ben picks camera scope + gate; then --manifest GATE -> commit manifest to annotations_backup_arctic/ before any delete.
Decision (Ben 2026-12-24): KAMERA only. Nikon frames are not deleted; they stay for another round of active learning.
  Manifest step: --manifest GATE --kamera-only (arctic-bowhead 47c71fc). Gate still to pick from the table.
Status 2026-12-24 08:10 UTC (check-in): 40 of 43 arm-A jobs COMPLETED. 56602453 FAILED in 44 s (ImportError kornia HardNet; file intact,
  import fine on retest: transient FS error), which cancelled table 56669260. fl104_R was short (6,367 of 10,092 frames): the manifest rebuild
  added the rest of the right view while it ran. Resumed as 56725399 (A, fl104_R). fl113 C/L/R (56669225/28/32) still RUNNING.
  Table re-chained as 56725400 -> experiments/screen_armA_n50/screen_table_56725400.txt.
  Round 1: released arm C 56602457-79; 56725401 arctic_arms.py --round 1 (afterok C + 56725399); 56725402 B n50 pre-fill on B's 50 frames.
Result 2026-12-24 12:20 UTC: all 43 arm-A screen jobs COMPLETED (56602453 rerun by boem-95 as 56672620; fl104_R finished by boem-95 56672034,
  so my 56725399 ran 0 frames). My table 56725400 FAILED in 6 s by design: boem-95's per-flight deletes (56673101-27, gate 0.65 confirmed by
  Ben, KAMERA only) had already thinned fl102 C/L/R (fl102_C 679 links left), so its coverage assert refused. SUPERSEDED by boem-95's entries
  56672034+56672035 and 56673101-56673127+56673161 (held-in table/manifest: screen_armA_n50/screen_table_heldin_56673161.txt). Not resubmitted.
  Round 1 still mine: C pass 14/23 done at 12:11 UTC, then 56725401 select, 56725402 B pre-fill, then upload to LS 227. Held-in deletion must
  re-run its manifest after round_1/selection.csv exists.

## 56672034 + 56672035 — 2026-12-24 — Arctic Phase 5: gate 0.65 confirmed; fl104_R resume + screen/manifest job (replaces 56669260); interim manifest
Session: boem-95
Why: [arctic] Ben 2026-12-24 confirmed gate 0.65 (A n50 on LS 226: 3.9% of empties flagged, 4/5 KAMERA animal frames; 0.30 keeps no extra
  frame). Run the manifest on what is done, queue the rest. KAMERA only (Nikon stays, per the 12-24 decision).
  Found: 56602448 (fl104_R) COMPLETED on 5,367 frames, but the 12-24 manifest re-run grew 20250808_KAMERA_fl104_R to 10,092 symlinks, and nothing
  was queued to finish it (56669260's completeness assert would have failed). 56672034 resumes it (arctic_detect.py skips frames already written).
  Also screen_armA_n50/ did not exist (56669260's -o target); created.
  56669260 CANCELLED -> 56672035: afterok on the same 43 detect jobs + 56672034; table + `--manifest 0.65 --kamera-only`
  -> /blue/ewhite/b.weinstein/BOEM/arctic/experiments/screen_armA_n50/screen_table_56672035.txt and manifest_kamera_0.65_56672035.csv.
  Detect jobs queued on Priority (est. start 12-24 02:25 for 56602451, 12-26 06:07 for the rest).
  Interim (login node, the 11 flights complete now: fl101 C/L/R + 8 Nikon dirs) ->
  screen_armA_n50/screen_table_interim_20261224.txt, manifest_kamera_0.65_interim_20261224.csv:
  @0.65 KAMERA center 4,219/4,681 deletable (90.1%), oblique 8,238/9,362 (88.0%); manifest 12,457 frames, 0.22 TB (fl101 only).
  Deletes nothing.
Next: before any delete — (1) round-1 selections for A, B (random from ALL frames), C must exist, since exempt() reads round_*/selection.csv and
  round 1 has none yet (56602586/87 cancelled; C pass 56602457-79 held); re-run the manifest after that; (2) commit the final manifest to
  annotations_backup_arctic/; (3) separate delete step reads that manifest.
Update 2026-12-24: 56672035 went DependencyNeverSatisfied: 56602453 (20250813_NIKON_208_105NCZ_8) had FAILED on 12-23 19:36 after 44 s with
  ImportError (kornia HardNet, mid-load .venv change; imports clean on re-test). Resubmitted as 56672620; 56672035 dependency swapped to it.
  4 detect jobs running (56602451/52/54/55); ewhite cap is 10 GPUs, hpg-b200 has ~2,200 jobs pending.

## 56673101-56673127 + 56673161 — 2026-12-24 — Arctic Phase 5 DELETE: per-flight detect->delete for new KAMERA (fl105-fl113) + test fl102 C/L/R @0.65
Session: boem-95
Why: [arctic] Ben 2026-12-24 approved one-step detect+delete for flights no round-1 selection draws from: the 24 new KAMERA dirs and the
  KAMERA test flight fl102 C/L/R (1,500 test-sample frames exempt; all 681 LS 226 frames verified inside test_sample.csv). Nikon test
  flights excluded (KAMERA-only decision). Held-in flights keep the two-step path (round-1 A/B/C selections first).
  scripts/arctic_flight_delete.py (arctic-bowhead 96f43ec), one CPU job per flight, afterok on that flight's arm-A n50 detect job:
  screen at 0.65 via arctic_empty_screen.frames() (asserts full coverage; exempt = test sample, arm selections, arm D, arm E) ->
  manifest annotations_backup_arctic/deletions/<flight>_gate0.65.csv -> git commit + push arctic-bowhead (flock) -> unlink RGB original
  + imagery/ symlink (meta.json kept). Refuses with nothing deleted on: Nikon, no box in the pass, >99% of the flight, original outside
  NOAA/2025_bowhead or not _rgb.jpg, failed push. Dry run on fl101_C matched the interim (4,219 of 4,681).
  delete job <- detect job flight:
  56673101 <- 56668562 20250801_KAMERA_fl102_C
  56673102 <- 56668563 20250801_KAMERA_fl102_L
  56673103 <- 56668564 20250801_KAMERA_fl102_R
  56673104 <- 56669197 20250811_KAMERA_fl105_C
  56673105 <- 56669198 20250811_KAMERA_fl105_L
  56673106 <- 56669200 20250811_KAMERA_fl105_R
  56673107 <- 56669201 20250812_KAMERA_fl106_C
  56673108 <- 56669202 20250812_KAMERA_fl106_L
  56673109 <- 56669203 20250812_KAMERA_fl106_R
  56673110 <- 56669204 20250813_KAMERA_fl107_C
  56673111 <- 56669205 20250813_KAMERA_fl107_L
  56673112 <- 56669206 20250813_KAMERA_fl107_R
  56673113 <- 56669207 20250815_KAMERA_fl108_C
  56673114 <- 56669208 20250815_KAMERA_fl108_L
  56673115 <- 56669209 20250815_KAMERA_fl108_R
  56673116 <- 56669210 20250817_KAMERA_fl109_C
  56673117 <- 56669211 20250817_KAMERA_fl109_L
  56673118 <- 56669212 20250817_KAMERA_fl109_R
  56673119 <- 56669213 20250819_KAMERA_fl111_C
  56673120 <- 56669214 20250819_KAMERA_fl111_L
  56673121 <- 56669217 20250819_KAMERA_fl111_R
  56673122 <- 56669218 20250822_KAMERA_fl112_C
  56673123 <- 56669221 20250822_KAMERA_fl112_L
  56673124 <- 56669222 20250822_KAMERA_fl112_R
  56673125 <- 56669225 20250822_KAMERA_fl113_C
  56673126 <- 56669228 20250822_KAMERA_fl113_L
  56673127 <- 56669232 20250822_KAMERA_fl113_R
  56672035 CANCELLED (would fail its completeness assert on deleted flights) -> 56673161: held-in only, afterok on the 12 held-in detect
  jobs, table + --manifest 0.65 --kamera-only -> screen_armA_n50/screen_table_heldin_56673161.txt, manifest_kamera_0.65_heldin_56673161.csv.
Next: on each delete job, check log for frames/TB deleted and that the manifest commit is on origin/arctic-bowhead; total TB freed.
  A rerun of a delete job after it deleted will fail the coverage assert by design (manifest already in git).
Result: 23/27 COMPLETED 2026-12-23 22:44 - 12-24 05:27 (4-21 s each). 91,122 frames / 2.389 TB deleted; 23 manifests on
  origin/arctic-bowhead annotations_backup_arctic/deletions/; 0 of the manifest originals remain on disk. /blue/ewhite 46T/58T after.
  Deleted per flight 86-98%: fl102 86.4/90.8/90.8 (C/L/R; 1,000 test-sample frames exempt), fl105 94-96, fl106 98, fl107 L/R 98.7/98.8,
  fl108 93-94, fl109 95 (150 frames), fl111 94-95, fl113 95-97.
  REFUSED (nothing deleted, by design): 56673110 fl107_C 99.1% > 99% cap (6,447 of 6,503, 152.6 GB; siblings L/R deleted at 98.7-98.8%,
  so consistent, not a broken pass); 56673122-24 fl112 C/L/R: 11 frames each, 0 boxes (tiny flight, ~1 GB total). Left for Ben.
  56673161 COMPLETED: held-in KAMERA @0.65 would delete 68,537 frames / 1.69 TB, but it predates round_1/selection.csv, so it is STALE
  for deletion; re-run after boem-91's 56725401 writes the round-1 selection. 56725400 (boem-91's screen) failed on thinned fl102_C, superseded.
Decision (Ben 2026-12-24, session boem-91 follow-up): offered a hold on 56673101-27 because NOAA retention of the originals (incl. fl105-fl113,
  delivered after the 12-12 decision) is unverified and /blue has no image backup (git keeps only the filename manifests). Ben: no hold, keep going.
Result fl102 (2026-12-23 local): test-flight detects 56668562/63/64 COMPLETED (2:52-2:59 h); deletes 56673101/02/03 COMPLETED:
  fl102_C 4,314 frames 0.095 TB, fl102_L 4,524 / 0.103 TB, fl102_R 4,536 / 0.101 TB (13,374 frames, 0.30 TB); manifests 7d5bdd3, 0f0e2cb, 2ecafe7
  on arctic-bowhead. /blue/ewhite then at 48T/58T (most of the ~10 T drop is not from these deletes).
  LS 226 re-scored (read-only export ls226_live_20261223_205602.json merged -> test_ls226/ls226_merged_20261224.json: 908 frames, 7 animal, 286 boxes),
  A n50 from screen_armA_n50/test_flights: @0.65 KAMERA empties deleted 94.5%, KAMERA animal frames 5/6, boxes 11/21. Misses at every gate:
  fl102_C 230542 (1 beluga) and Nikon KBB_0372 flock. New animal frame fl102_L 221027 (beluga + calf + bird) kept to 0.80.
  Artifact (private): https://claude.ai/artifact/6zbPQWYM5unT8pqr6CSdFc

## 56691835 — 2026-12-23 — NEAQ batched ingest chunk 20261223_222226: Globus transfer (slurm/ingest_cpu.sh, branch batched-ingest 344ca67)
Session: boem-9b
Why: first real run of the batched ingest loop (scripts/ingest.py, Ben 2026-12-23): pull a survey from Globus in chunks, top-20
  frames per chunk by max detection score to ONE Label Studio project per survey ("NEAQ"), retrain detector + classifier, re-predict
  the chunk, delete predicted empties, next chunk. Ledger of every remote file means deleted frames are never re-pulled.
  The local NEAQ copy was deleted first (Ben: originals live at USGS "UBFAI - Miscellaneous Imagery", 835dc0aa…; all 74,404 JPGs
  verified there by name+size): 25,197 files / 468.5 GB, manifest /blue/ewhite/b.weinstein/BOEM/ingest/neaq/history/local_copy_deleted_20261223.tsv
  (old Aug-2026 deletion list + pre-reset ledger archived in the same history/ dir). slurm/submit_neaq.sh + neaq_flights.txt now point at missing dirs.
  Chunk 1 = first 10 leaf folders in path order (2022.02.06 … 2022.03.26 whale), 10,892 frames, 174.0 GB.
  State: /blue/ewhite/b.weinstein/BOEM/ingest/neaq/{ledger.csv,chunks.csv}; advance with `uv run python scripts/ingest.py --survey neaq next`
  from the batched-ingest worktree (detect = one GPU job per folder, then CPU upload job).
Next: next -> detect jobs (e2bc547c, floor 0.30) -> upload 20 frames to LS "NEAQ". pull/train/rescreen/delete stages still to build.
Result 56691835: COMPLETED in 5 min — 10,892 files / 174 GB transferred and size-verified (Globus task 6c7aadf5-ff49-11f1-ac47-0effe8d0743d).

## 56692663-56692672 — 2026-12-23 — NEAQ ingest chunk 20261223_222226: detect (slurm/ingest_detect.sh, one job per folder, e2bc547c floor 0.30)
Session: boem-9b
Why: detect stage of the batched ingest loop (branch batched-ingest c47a9a1); outputs /blue/ewhite/b.weinstein/BOEM/ingest/neaq/chunks/20261223_222226_detect/.
  Submitted by `scripts/ingest.py --survey neaq next`. All stages are now built: upload (GPU, classifier pre-fill, top 20 frames
  to LS "NEAQ") -> annotate -> pull (CSV + raw JSON pushed to git, then tasks deleted) -> train (scripts/ingest_train.py) ->
  rescreen -> delete (frames with no box >= 0.65 go, annotated + 1% audit kept, manifest pushed first) -> next chunk.
  Automation: scrontab, hourly at :17, slurm/ingest_next.sh -> ~/logs/ingest_next.log (advances one stage per run; lock-protected).
Next: hourly runner submits the upload GPU job when all ten finish.

## 56693776 — 2026-12-23 — NEAQ ingest train-stage SMOKE (slurm/ingest_gpu.sh scripts/ingest_train.py, 1 epoch, 200 Gulf tiles, 1 classifier epoch)
Session: boem-9b
Why: exercise ingest_train.py end to end before real annotations exist, on 1,548 OLD human labels for 220 chunk-1 frames
  (/blue/ewhite/b.weinstein/BOEM/ingest/neaq/smoke_annotations/old_neaq_labels.csv). Out ingest/neaq/models/smoke_test/ — throwaway,
  not used by the loop. Found while building: production classifier 0139af8c has no Eubalaena glacialis class (NEAQ's main species);
  ingest_train adds missing species as new classes (old head rows kept).
Next: check it writes detector.ckpt + classifier.ckpt + summary.json; then delete models/smoke_test and smoke_annotations.
Update 2026-12-23 (boem-9b): ingest runner changed to DAILY at 05:17 (Ben); `next` now advances stage after stage until it must wait (batched-ingest).

## 56777299-56777300 — 2026-12-24 — NEAQ end-to-end test of the unified source (slurm/run_batch.sh, branch project-sources)
Session: boem-d3
Why: projects refactor PR B (stacked on #46): Globus is now just a source. Stage 3 frames of /neaq/2022.02.06 chosen from a
  Globus listing (56777299, CPU), then main.py project=neaq on them (56777300, GPU, afterok) with retention delete_empties.
  No LS upload (n_images/human_review.n = 0), cache_only=True; retain() runs right after the cache is written.
  Batch /blue/ewhite/b.weinstein/BOEM/neaq/batches/20261224_121643; ledger /blue/ewhite/b.weinstein/BOEM/neaq/ledger.csv.
  Ingest scrontab (batched-ingest ingest_next.sh) commented out the same day: that loop is retired.
Next: check 3 frames transferred + ledger rows, cache has predicted_frames.txt, retain manifest in neaq/deletions/.
Result: 56777299 FAILED in 3 s — scripts/stage_batch.py could not import src (no sys.path insert); 56777300 cancelled.
  Fixed (stage_batch inserts the repo root). Local re-check staged 3 frames by Globus into neaq/batches/e2e_local_check
  (3 x ~10.5 MB, sizes verified, 3 ledger rows). Resubmitted the whole chain below.

## 56777597-56777598 — 2026-12-24 — NEAQ unified-source e2e, resubmitted (slurm/run_batch.sh, branch project-sources 06850dc)
Session: boem-d3
Why: rerun of 56777299-300 after the import fix. Same settings: 3 frames of /neaq/2022.02.06 (the ledger now excludes the 3
  staged locally, so these must be 3 different frames), main.py project=neaq, no LS upload, cache_only=True, retain() after the cache.
  Batch /blue/ewhite/b.weinstein/BOEM/neaq/batches/20261224_122005.
Next: 3 new frames + ledger rows; .prediction_cache/predicted_frames.txt; manifest in neaq/deletions/; empties gone from the batch.
Result: both COMPLETED (stage 1m09s, run 1m35s). The folder holds only 4 frames, so the ledger left 1 new one
  (NEAQ_20220206_0001.JPG): ledger exclusion works. Cache written with predicted_frames.txt; retain() ran and kept the frame
  (max box 0.727 >= gate 0.65), manifest /blue/ewhite/b.weinstein/BOEM/neaq/deletions/20261224_122005_20261224_122614.csv.
  Deletion itself is covered by tests/test_sources.py, not this run. Comet rejected its API key ("invalid on www.comet.com"),
  as it has on every Arctic fine-tune since at least 56165775: nothing is logging to Comet; key needs replacing (Ben).
Next: PRs for project-sources and release-1.2.
