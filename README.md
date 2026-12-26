# BOEM aerial wildlife pipeline

Detects and identifies birds and marine animals in aerial survey imagery, sends the frames worth checking to
human annotators, and retrains on what they label. It runs on HiPerGator (SLURM) with
[DeepForest](https://github.com/weecology/DeepForest) models, [Label Studio](https://labelstud.io) for
annotation and [Comet](https://www.comet.com) for experiment tracking.

## Install

```bash
git clone https://github.com/weecology/BOEM.git
cd BOEM
uv sync
```

Credentials live in the repo root and are gitignored. A new git worktree needs them linked in.

| File | Holds | Needed for |
| --- | --- | --- |
| `.label_studio.config` | `api_key=...` | every pipeline run (`main.py` stops without it) |
| `.comet.config` | Comet API key | logging runs |
| `.env` | `GLOBUS_CLIENT_ID`, `GLOBUS_CLIENT_SECRET` | SageMaker Ground Truth transfers (`src/sagemaker_gt.py`) |

Globus sources also need the Globus CLI: `module load globus/3.18.0` and a one-time `globus login`.

## Projects

Each survey is a project, `boem_conf/project/<name>.yaml`. It names the project's data root, where its frames
come from, what happens to them after prediction, and every path it writes, so projects never share
annotations, crops, checkpoints, Comet projects or Label Studio projects. `tests/test_project_configs.py` checks
that every path a project writes stays under its root.

| Project | Frames come from | After prediction | Root |
| --- | --- | --- | --- |
| `gulf` (default) | folders on disk | keep | `/blue/ewhite/b.weinstein/BOEM` |
| `arctic` | folders on disk (symlinked RGB frames) | keep | `/blue/ewhite/b.weinstein/BOEM/arctic` |
| `neaq` | Globus, "UBFAI - Miscellaneous Imagery" | delete empties | `/blue/ewhite/b.weinstein/BOEM/neaq` |

To add a project, copy `arctic.yaml` (disk) or `neaq.yaml` (Globus) and change `project.name`, `project.root`,
`project.label_studio` and `comet.project`.

## Run

A run works on one folder of frames, `image_dir`. Choosing which frames go in that folder works the same way for
every source: a whole folder, n frames at random, or everything. Disk frames are used where they are; Globus
frames are listed first and only the chosen ones are transferred.

```bash
# One flight already on disk (Gulf is the default project)
uv run python main.py image_dir=/blue/ewhite/b.weinstein/BOEM/imagery/<flight>
uv run python main.py project=arctic image_dir=/blue/ewhite/b.weinstein/BOEM/arctic/imagery/<flight>

# A batch: n frames from a folder, staged on a CPU job, then the pipeline on a GPU job
slurm/run_batch.sh gulf <flight> 5000
slurm/run_batch.sh neaq 2022.02.06 500

# Stage only, and print the folder to pass as image_dir
uv run python scripts/stage_batch.py neaq 2022.02.06 --n 500
```

A run then:

1. Predicts every frame with the project's detector and classifier and writes `<image_dir>/.prediction_cache/`.
   The cache is stamped with the models and score floor and is reused when they match.
2. Applies the project's retention. `delete_empties` writes a manifest to `<root>/deletions/`, then deletes frames
   with no box at the gate (`predict.min_score`), keeping annotated frames and `project.audit_frac` of the empties.
   It refuses unless the cache covers every frame, so a batch run sets `active_learning.pool_limit=null`.
   Globus projects record every frame in `<root>/ledger.csv` and never pull one twice.
3. Selects frames for annotators. `active_learning.strategy` is one of `random`, `taxonomy`, `target-labels`,
   `rarest`, `most-detections` or `model-disagreement`. The human review band (`human_review`) adds boxes the
   classifier is unsure of or the two classifiers disagree on, and `active_testing` keeps `active_testing.n_images` unannotated Test frames
   per flight, drawn at random from every frame before detection, so animals the detector misses are counted too.
   A `delete_empties` project draws them only on a batch's first run, before frames are deleted.
   Each project sets its Train targets in its config: seals for Gulf and Arctic, whales for NEAQ.
4. Uploads them to the project's Label Studio projects with the model's boxes pre-filled.
5. Writes the flight report from predictions plus human labels, and a flythrough video.

GPU and CPU work are split on HiPerGator, which cancels a GPU job idle for an hour: run with `cache_only=True`
on the GPU, then `report_only=True` on a CPU job to build the report from the cache.

`AGENTS.md` lists the small end-to-end run used to check a change (one flight, `active_learning.pool_limit=100`,
one image each for active learning and active testing).

## Labels

Annotators work in Label Studio. Every project has three Label Studio projects, named from
`project.label_studio` (for example `NEAQ - Train`, `NEAQ - Test`, `NEAQ - Review`):

| Instance | Label Studio project | Filled by | CSVs |
| --- | --- | --- | --- |
| `train` | `<label> - Train` | active learning | `<root>/annotations/train/` |
| `validation` | `<label> - Test` | active testing (held-out set) | `<root>/annotations/validation/` |
| `review` | `<label> - Review` | the human review band | `<root>/annotations/review/` |

Pulling labels downloads completed tasks to those CSV folders and backs them up; tasks are deleted from the server
only after the backup is pushed, and for now only for Gulf. Unlabeled tasks are never touched. The label scripts
take `--project` (default `gulf`).

```bash
uv run python scripts/pull_annotations.py status             # add --project arctic before the verb for other projects
uv run python scripts/pull_annotations.py pull               # writes a manifest
uv run python scripts/pull_annotations.py review <manifest>  # check what came down
uv run python scripts/pull_annotations.py delete <manifest>  # only once the backup is pushed
uv run python scripts/backup_annotations.py --check          # report labels not yet backed up
```

## Models

The default detector and classifier are set in `boem_conf/boem_config.yaml` (`detection_model.checkpoint`,
`classification_model.checkpoint`, `hierarchical.checkpoint`), and a project can override them. A promotion is a
PR that changes those lines, plus `scripts/tag_production.py`, which moves the Comet `production` tag the
webapp reads. `CHANGELOG.md` records each release's models and their measured recall and precision.

## Training

**Combined training** makes a new general detector and classifier from every project's labels. It is a manual reset,
not part of the active learning loop: run it to give all projects, and new ones, a better starting point.

```bash
sbatch slurm/submit_prepare_annotations.sh    # tiles new labels of every project, rewrites the split files
sbatch slurm/submit_combined_detector.sh      # new detector, backbone included, from the general bird detector
sbatch slurm/submit_USGS_classification.sh    # new species classifier from the same labels
```

`prepare_USGS.py` reads every config in `boem_conf/project/`, so a new project's labels flow in by themselves. Its log
ends with a table of how many labelled frames of each project reached train, test or the holdout, and it lists the
unused ones. The previous split files are kept in `training/splits/`. Flights in a project's `holdout_flights` are
never in the detector's train or validation set; Gulf's are the zero-shot test. The classifier trains on
every project too, and skips species with too few images (see `USGS_classification.py`).

**Project training** fine-tunes the shared detector and classifier on one project's labels (its Train and Review
downloads, without its holdout flights and Test frames). It always starts from the shared models and mixes in Gulf
data against forgetting. Run it when a project has a useful batch of new labels.

```bash
sbatch slurm/submit_project_finetune.sh arctic round_1   # -> <project.root>/models/round_1/
```

`summary.json` there has both models' scores before and after on the project's validation and Test frames and on Gulf
validation data. Nothing is promoted: to use the new models for the project, set the two checkpoints and the
classifier temperature in `boem_conf/project/<project>.yaml`.

## Scripts

| Purpose | Scripts |
| --- | --- |
| Run batches | `stage_batch.py`; `slurm/run_batch.sh`, `slurm/submit_all_flights.sh`, `slurm/submit_arctic_zeroshot.sh` |
| Training data and models | `prepare_USGS.py`, `USGS_classification.py`, `USGS_hierarchical.py`, `USGS_backbone.py`, `project_finetune.py`, `build_hcast_label_csv.py`, `taxonomy_hier.py` |
| Thresholds | `threshold_sweep.py`, `review_load_by_threshold.py` |
| Labels | `pull_annotations.py`, `download_annotations.py`, `delete_unlabeled_tasks.py`, `backup_annotations.py`, `upload_full_flight.py` |
| Evaluation | `classifier_confusion.py`, `score_flights.py`, `survey_metrics.py` |
| Land filter | `fit_land_filter.py`, `screen_land.py`, `mine_land_examples.py`, `upload_land_project.py`, `upload_land_validation.py` |
| Video | `flight_flythrough_video.py`, `find_tursiops_flythrough_targets.py` |
| Release | `tag_production.py`, `log_production_metrics.py`, `upload_detection_to_hf.py` |

Each SLURM script in `slurm/` is submitted from the repo root (`sbatch slurm/<script>.sh`) and says at its top
what it runs.

## Layout

```
boem_conf/          Hydra config: boem_config.yaml, project/, annotation/, classification_model/, hierarchical/, server/
src/
  pipeline.py       one run over image_dir: predict, retain, select, upload, report
  sources.py        list, choose and stage frames from disk or Globus; retain after prediction
  detection.py      DeepForest detector load, train, predict
  classification.py DeepForest crop classifier; hierarchical.py and hcast/ for H-CAST
  active_learning.py frame selection strategies and the human review band
  label_studio.py   Label Studio upload, download and task deletion (annotators.py, sagemaker_gt.py for others)
  report.py         flight reports; visualization.py, land_filter.py, spatiotemporal_metadata.py
scripts/            the workflows in the table above
slurm/              reusable SLURM submit scripts
tests/              pytest suite
JOB_LEDGER.md       every SLURM job run from this repo: why, result, next
```

## Development

```bash
uv run pytest tests
```

Work on a branch in its own worktree (the shared checkout stays on `main`), keep each PR to one change, and
record every SLURM job in `JOB_LEDGER.md` before submitting it. Releases follow `CHANGELOG.md`.

## License

MIT, see [LICENSE](LICENSE).
