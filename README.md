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

### Batched imagery ingest from Globus (Arctic / NOAA)

Partner deliveries (NOAA bowhead, many TB per season) do not fit on /blue all at once, and we delete
predicted-empty frames after screening. A folder-level Globus sync would re-send every deleted frame, so
**never sync a delivery folder**. Instead, every file we have ever received is recorded in an ingest ledger,
and each transfer is an explicit file list of what the ledger has not seen.

Collections:
- Destination: guest collection **"UF - Alaska Fisheries Science Center"** (on UFRC HiPerGator, owner
  b.weinstein@ufl.edu). Its root on /blue: confirm with `globus collection show <DST_ID>` (NOAA deliveries
  so far are under `/blue/ewhite/b.weinstein/BOEM/NOAA/`).
- Source: NOAA's collection, which must be shared read-only with us so that *we* pull. If NOAA pushes into
  the guest collection themselves, the ledger cannot stop re-sends; in that case have them push only new
  dated folders.

Ledger: `/blue/ewhite/b.weinstein/BOEM/arctic/ingest_ledger.csv`, one row per remote file:
`remote_path, basename, bytes, batch_id, status, detector_ckpt, threshold, max_score, n_boxes, decided_at`.
`status` is `listed -> transferred -> screened -> kept | deleted | audit_kept`. The 2025 delivery already
on disk is batch 0. The key is `remote_path` + `bytes`; `basename` + `bytes` is the fallback that catches
renamed or moved folders. Nikon basenames (`KBB_####`) repeat across cards, so basename alone is not a key.
A file with a known name and a different size is a conflict, held for a person to look at.

One batch:
1. **List** the source: `globus ls -r --format json <SRC_ID>:<path>`.
2. **Diff** against the ledger; take new files up to the space budget (about 1-1.5 TB per batch; check
   `df -h /blue/ewhite`). Decide per batch whether `_ir.tif` / `_meta.json` come along (the pipeline
   currently uses RGB only).
3. **Transfer** with `globus transfer --batch <list> <SRC_ID> <DST_ID>`, then `globus task wait`. The
   transfer runs on Globus's servers: submit it from a CPU job or a login node, never from a GPU job
   (the idle-GPU watchdog cancels those).
4. **Screen** with the current Arctic detector (`scripts/arctic_detect.py`, cache floor 0.30).
5. **Decide**: keep frames with a box at or above the threshold; keep a random audit sample of the empties;
   delete the rest. Write the checkpoint and threshold into every row, so every deletion can be traced to
   the model that made it.
6. **Record** the outcome in the ledger, commit it, and log the batch in `JOB_LEDGER.md`.

What survives deletion: the manifest row (GPS, time, altitude), the raw boxes down to 0.30 (so the threshold
can be raised later without a re-pull), and the audit frames (to estimate the miss rate and supply ice
negatives). NOAA keeps the originals, so a deletion can be undone: a re-pull is just another batch list
built from `status == deleted` rows.

Auth (interactive, once; the refresh tokens in `~/.globus/` then serve SLURM jobs):
```bash
module load globus/3.18.0
globus login --no-local-server     # paste the code back from the browser
globus whoami
globus ls <DST_ID>:/               # if this asks for consent, run the `globus session consent ...` it prints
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