# BOEM Active Learning Pipeline

A machine learning pipeline for detecting and annotating birds in aerial imagery.

## Project Structure

```
BOEM/
├── boem_conf/                         # Hydra configuration
│   ├── boem_config.yaml               # Top-level defaults
│   ├── classification_model/
│   │   ├── finetune.yaml              # DeepForest classifier settings
│   │   ├── hierarchical.yaml          # H-CAST classifier settings
│   │   └── USGS.yaml                  # Legacy classification config
│   ├── server/
│   │   └── serenity.yaml              # Label Studio server creds
│   ├── Detection/                     # (reserved)
│   ├── Images/                        # (reserved)
│   └── with/                          # (reserved)
│
├── src/                               # Pipeline source
│   ├── active_learning.py             # Pool prediction, selection, human review
│   ├── classification.py              # DeepForest crop classification train/ft
│   ├── detection.py                   # DeepForest detection train/infer
│   ├── hierarchical.py                # H-CAST wrapper + inference adapter
│   ├── label_studio.py                # LS auth, SFTP upload, task import/export
│   ├── pipeline.py                    # Orchestrates detection + classification
│   ├── pipeline_evaluation.py         # Eval metrics and summaries
│   ├── data_ingestion.py              # Data loading utilities
│   ├── data_processing.py             # Crop writing and preprocessing
│   ├── visualization.py               # Crop visualization, video helpers
│   ├── sagemaker_gt.py                # Optional SageMaker Ground Truth pipeline
│   ├── propagate.py                   # Result propagation utilities
│   ├── cluster.py                     # Clustering helpers
│   └── utils.py                       # Shared helpers
│
├── tamu_hcast/                        # H-CAST module (third-party)
│   ├── cast_models/                   # CAST model definitions
│   ├── deit/                          # Training/eval scripts and datasets
│   ├── data/                          # Dataset metadata
│   └── README.md
│
├── tests/                             # Pytest suite
│   ├── test_active_learning.py
│   ├── test_classification.py
│   ├── test_data_ingestion.py
│   ├── test_data_processing.py
│   ├── test_detection.py
│   ├── test_pipeline_evaluation.py
│   ├── test_propagate.py
│   ├── test_sagemaker.py
│   └── test_visualization.py
│
├── main.py                            # Entry point (Hydra)
├── pyproject.toml                     # uv project metadata and deps
├── environment.yml                    # Legacy conda env (deprecated)
├── README.md                          # This file
└── scripts, utilities, and notebooks (various)
```

## Components

### Source Code (`src/`)

- **data_ingestion.py**: Handles data loading and initial preparation
- **data_processing.py**: Implements data preprocessing and transformations
- **model_training.py**: Contains model training logic
- **pipeline_evaluation.py**: Evaluates pipeline performance and model metrics
- **model_deployment.py**: Manages model deployment
- **monitoring.py**: Provides monitoring and logging capabilities
- **reporting.py**: Generates reports for pipeline results
- **annotation/**: Contains annotation-related functionality
  - **pipeline.py**: Implements the annotation pipeline

### Tests (`tests/`)

Contains test files corresponding to each component in `src/`. Uses pytest for testing.

### Configuration (`conf/`)

Contains YAML configuration files managed by Hydra:
- **config.yaml**: Main configuration file defining pipeline parameters

### Globus Authentication

For non-interactive Globus uploads:

1. Register a "Confidential" application at [Globus Developers Console](https://developers.globus.org)
2. Add to your `.env` file:
``` .env
GLOBUS_CLIENT_ID=your_client_id_here
GLOBUS_CLIENT_SECRET=your_client_secret_here
GLOBUS_SOURCE_COLLECTION_ID=your_source_collection_id
GLOBUS_DEST_COLLECTION_ID=your_dest_collection_id  # Optional, defaults to UMESC-UF Pipeline
```

### Batched survey ingest (Globus, chunk by chunk)

Surveys too big to hold on /blue at once (NEAQ, NOAA Arctic, ...) are processed a chunk at a time with
`scripts/ingest.py`. Each survey has a config, `boem_conf/surveys/<survey>.yaml`: the source collection and path,
the folder it lands in on /blue, a chunk budget in GB, its single Label Studio project, frames per chunk, and the
detection gate.

**Never sync a survey folder with Globus.** Deleted frames would come back. Instead, every remote file has one
row in a ledger, and each transfer is an explicit list of files the ledger has never received.

```
/blue/ewhite/b.weinstein/BOEM/ingest/<survey>/ledger.csv   one row per remote file: new -> transferred -> kept | deleted | audit_kept
/blue/ewhite/b.weinstein/BOEM/ingest/<survey>/chunks.csv   one row per chunk: stage, SLURM jobs, detector
```

A chunk is whole leaf folders, up to the budget. It moves through these stages:

```
transfer -> detect -> upload -> annotate -> pull -> train -> rescreen -> delete -> done
                                  ^ waits on annotators (days)
```

- **transfer**: `globus transfer --batch`, then sizes checked on disk (CPU job).
- **detect**: the current detector over every frame, boxes kept down to 0.30 (one GPU job per folder).
- **upload**: the top `n_annotate` frames by max detection score (>= gate), skipping frames that already have human
  labels, go to the survey's single Label Studio project, pre-filled with the detector's boxes.
- **annotate**: done when every uploaded frame has an annotation.
- **pull / train / rescreen / delete**: pull and back up the labels, retrain the detector and classifier, re-predict
  the chunk with the new models, delete frames with no box at the gate (keeping annotated frames and an audit
  sample), and record every deletion in the ledger. *(Not built yet.)*

To see where a survey is and move it on, run this from the repo root; it is safe to run any time:

```bash
uv run python scripts/ingest.py --survey neaq status   # ledger counts + chunk table
uv run python scripts/ingest.py --survey neaq next     # advance the oldest open chunk one stage, or say what it waits on
uv run python scripts/ingest.py --survey neaq rerun    # resubmit the current stage after a failed job
```

Setting up a new survey: write its yaml, then `ingest.py --survey X list` (recursive remote listing into the ledger).
If part of the survey is already on disk or was deleted earlier, run `adopt --kept --deleted <manifest>`.

Globus auth, once per account, on HiPerGator (the tokens in `~/.globus/` then serve SLURM jobs):

```bash
module load globus/3.18.0
globus login --no-local-server
globus session consent --no-local-server 'urn:globus:auth:scope:transfer.api.globus.org:all[*https://auth.globus.org/scopes/5dbaf795-8a7e-4dca-91aa-6e10d610c2b3/data_access]'
```

## Installation (uv)

1. Clone the repository and sync dependencies:
```bash
git clone https://github.com/your-username/project-name.git
cd project-name
uv sync
```

This installs PyTorch 2.4 + CUDA 12.1 and DGL from the indexes defined in `pyproject.toml`.

**DGL on Linux x86_64:** We use DGL from PyPI (the [data.dgl.ai](https://data.dgl.ai) wheel index often returns 403). The PyPI build of DGL 2.1 on Linux does not ship the optional GraphBolt C++ library. A small stub in `src/hcast/cast_models/graph_pool.py` pre-registers a dummy `dgl.graphbolt` so `import dgl` succeeds; the code only uses `dgl.geometry` (e.g. `farthest_point_sampler`), which works. Training and inference are unaffected. For GPU DGL when data.dgl.ai is available, you can switch the project to use that index and matching torch/CUDA versions.

## Usage

### Running the Pipeline

Using the Serenity container:
```bash
./run_ml_workflow.sh your-branch-name
```

Or directly with Python:
```bash
python main.py
```

### Configuration with Hydra

Hydra configs live under `boem_conf/`. The top-level defaults are in `boem_conf/boem_config.yaml`.

- Switch classification backend:
  - DeepForest (default):
    - `classification_model.backend: deepforest`
  - Hierarchical (H-CAST):
    - `classification_model.backend: hierarchical`
    - `classification_model.checkpoint: /path/to/best_checkpoint.pth` (optional; auto-discovers under `tamu_hcast/`)

Override at runtime:
```bash
python main.py classification_model=hierarchical
```

### Label Studio Integration

The pipeline can automatically upload images, import preannotations, and fetch completed annotations from Label Studio.

Prereqs:
- Get your Label Studio API key and save it to `.label_studio.config` at repo root in the format:
  ```
  api_key=YOUR_API_KEY
  ```
- Configure Label Studio in Hydra (`boem_conf/boem_config.yaml`):
  - `label_studio.url`: server URL (e.g., `https://labelstudio.naturecast.org/`)
  - `label_studio.folder_name`: remote folder path (server-side) where images are uploaded via SFTP
  - `label_studio.instances.{train,validation,review}.project_name`: Label Studio project titles to target
  - `label_studio.instances.{train,validation,review}.csv_dir`: where downloaded annotations CSVs are written
  - SFTP credentials (`server` group) for uploads: `user`, `host`, `key_filename`

Run:
```bash
python main.py
```

What happens:
- The pipeline connects to Label Studio using `LABEL_STUDIO_API_KEY` (set automatically from `.label_studio.config`).
- New predictions are uploaded via SFTP to `folder_name/input`, then imported as tasks with bounding box + taxonomy preannotations.
- Completed tasks are downloaded to per-flight CSVs under the configured `csv_dir` folders, then removed from Label Studio to avoid duplication.
- Images marked as completed are archived server-side.

Manual overrides:
- To disable checking Label Studio, set `check_annotations: false` in `boem_conf/boem_config.yaml`.

### Running Tests

```bash
pytest tests/
```

## Configuration

The pipeline uses Hydra for configuration management. Main configuration options are defined in `conf/config.yaml`.

Example configuration:
```yaml
data:
  input_dir: "path/to/input"
  output_dir: "path/to/output"

model:
  type: "classification"
  parameters:
    learning_rate: 0.001
    batch_size: 32

pipeline:
  steps:
    - data_ingestion
    - data_processing
    - model_training
    - evaluation
```

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Dependencies

Key dependencies include:
- Hydra
- PyTorch
- NumPy
- Pandas
- Pytest

See `requirements.txt` for a complete list.

## Development

### Code Organization

- Each component is a separate module in the `src/` directory
- Tests mirror the source code structure in the `tests/` directory
- Configuration is managed through Hydra
- Monitoring and logging are integrated throughout the pipeline using comet

### Testing

- Tests are written using pytest
- Each component has its own test file
- Run tests with `pytest tests/`

### Adding New Components

1. Create a new module in `src/`
2. Add corresponding test file in `tests/`
3. Update configuration in `conf/config.yaml`
4. Update `main.py` to integrate the new component
5. Create a branch and push your changes to the remote repository
6. Create a pull request to merge your changes into the main branch