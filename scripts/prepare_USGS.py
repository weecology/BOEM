"""Build the combined training set: every project's labels in one set of tiles and split files.

This feeds combined training, the manual reset that makes a new general detector (scripts/USGS_backbone.py)
and classifier (scripts/USGS_classification.py). Projects are the configs in boem_conf/project/; a new project's
labels flow in without changes here. Flights in a project's `holdout_flights` never enter train or test.

Stages:
0. Tile labelled frames whose annotations are newer than their tiles, for every project
1. Collect the tiles of every project into training/crops
2. Read all per-image tile CSVs there, including the pre-workflow UBFAI human annotations
3. Combine them and write train.csv, test.csv, zero_shot.csv (Gulf holdout) and the empty-capped
   train_max_empty_0_10.csv / test_max_empty_0_25.csv that training reads

The previous split files are copied to training/splits/<time>/ first. The run ends with a table of how many
labelled frames of each project reached train, test or the holdout; frames that reached none are listed in
training/splits/<time>/unused_frames.csv.

Usage (one SLURM job, tiling runs in parallel): sbatch slurm/submit_prepare_annotations.sh
"""

import sys
from pathlib import Path

# Add project root so we can import src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import glob
import os
import random
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import PIL.Image
import torch
from deepforest.utilities import read_file
from src.annotators import read_label_studio_csvs
from src.classification import DOLPHIN_FAMILY_LABELS
from src.data_processing import cap_empty_images, is_blacklisted_label
from src.project_labels import annotation_csvs, flight_of, frame_index, load_projects

# --- Paths ---
ANNOTATIONS_BASE = "/blue/ewhite/b.weinstein/BOEM/annotations"
DETECTION_CROPS_BASE = "/blue/ewhite/b.weinstein/BOEM/detection/crops"
# Read-only Globus source (annotations + raw imagery)
AWS_ANNOTATIONS_DIR = "/blue/ewhite/b.weinstein/BOEM/UBFAI Data Collection/annotation_aws"
AWS_IMAGERY_DIR = "/blue/ewhite/b.weinstein/BOEM/UBFAI Data Collection/imagery"
# Derived training artifacts (NOT inside the read-only Globus collection)
TRAINING_BASE = "/blue/ewhite/b.weinstein/BOEM/training"
UBFAI_IMAGES = AWS_IMAGERY_DIR  # crops are split off the AWS imagery in place
UBFAI_CROPS = os.path.join(TRAINING_BASE, "crops")
# Tiles of the other projects. Not their own detection/crops, which the pipeline writes to.
PROJECT_CROPS_BASE = os.path.join(TRAINING_BASE, "project_crops")
PATCH_SIZE = 1000
PATCH_OVERLAP = 0


def _detection_crop_parallel_workers() -> int:
    """Workers for per-image split_raster in Stage 0.

    Prefer SLURM allocation, then explicit override, then host CPU count.
    """
    for key in ("PREPARE_USGS_CROP_WORKERS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(key)
        if raw:
            return max(1, int(raw))
    return max(1, os.cpu_count() or 1)


def _detection_crop_worker(task: tuple) -> str:
    """Run split_raster for one image (pickled args; must stay top-level for spawn)."""
    root_dir, save_dir, image_path, records, patch_size, patch_overlap = task
    import pandas as pd
    from src import data_processing

    annotation_df = pd.DataFrame.from_records(records)
    data_processing.process_image(
        image_path=image_path,
        annotation_df=annotation_df,
        root_dir=root_dir,
        save_dir=save_dir,
        patch_size=patch_size,
        patch_overlap=patch_overlap,
        allow_empty=True,
    )
    return image_path


def _crops_base(project: str) -> str:
    return DETECTION_CROPS_BASE if project == "gulf" else os.path.join(PROJECT_CROPS_BASE, project)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare USGS detection data for training"
    )
    parser.add_argument(
        "--no-generate-detection-crops",
        action="store_true",
        help="Skip generating detection/crops from annotations. Default is to "
        "run it (only refreshes crop CSVs when annotation CSV is newer).",
    )
    parser.add_argument(
        "--regenerate-crops",
        action="store_true",
        help="Regenerate UBFAI crops via Dask even if they already exist on disk.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--max-test-images",
        type=int,
        default=None,
        help="Max unique images in test.csv (default: no limit).",
    )
    parser.add_argument(
        "--max-zeroshot-images",
        type=int,
        default=None,
        help="Max empty images in zero_shot.csv (default: no limit). All object images are always kept.",
    )
    parser.add_argument(
        "--no-update-labels",
        action="store_true",
        help="Do not overwrite UBFAI crop CSVs from detection/crops when dest exists. "
        "Default is to update (overwrite) so labels stay current.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_annotation_columns(ann: pd.DataFrame) -> pd.DataFrame:
    """Ensure xmin, ymin, xmax, ymax, label, image_path; drop geometry."""
    ann = ann.copy()
    if "geometry" in ann.columns:
        ann = ann.drop(columns=["geometry"])
    if "xmin" not in ann.columns and "left" in ann.columns:
        ann["xmin"] = ann["left"]
        ann["ymin"] = ann["top"]
        ann["xmax"] = ann["left"] + ann["width"]
        ann["ymax"] = ann["top"] + ann["height"]
    for col in ("xmin", "ymin", "xmax", "ymax", "label", "image_path"):
        if col not in ann.columns:
            raise ValueError(f"Annotation CSV missing column: {col}")
    ann["image_path"] = ann["image_path"].astype(str).apply(
        lambda p: os.path.basename(p)
    )
    return ann


def _load_aws_annotations() -> pd.DataFrame:
    """Load human-curated annotations from the AWS annotation directory.

    Only keeps rows from Sagemaker `private.us-east-1.*` jobs (human review).
    Tallgrass and Normandeau rows are machine predictions and must never enter
    the training ground truth. Also drops rows whose bname_parent has no
    matching .JPG in AWS_IMAGERY_DIR.
    """
    csv_files = glob.glob(os.path.join(AWS_ANNOTATIONS_DIR, "*.csv"))
    if not csv_files:
        print("No AWS annotation manifests found; skipping.")
        return pd.DataFrame()
    parts = [pd.read_csv(f, low_memory=False) for f in csv_files]
    aws = pd.concat(parts, ignore_index=True)

    before = len(aws)
    aws = aws[aws["source"].fillna("").str.startswith("private.")]
    print(
        f"AWS source filter: kept {len(aws):,} human rows, "
        f"dropped {before - len(aws):,} machine rows."
    )

    imagery_stems = {
        os.path.splitext(fn)[0] for fn in os.listdir(AWS_IMAGERY_DIR)
    }
    aws = aws[aws["bname_parent"].isin(imagery_stems)]

    # Remove NA labels
    aws = aws[~aws.label.isna()]

    # Preserve the raw annotator label so downstream debugging can tell apart
    # an empty marker that came from a "Bird" auto-empty vs. a FalsePositive
    # nuisance conversion vs. a real positive that got blanket-relabeled to
    # "Object". Carried through every concat/dedup below.
    aws["original_label"] = aws["label"].astype(str)

    print(
        f"AWS annotations after image filter: {len(aws):,} rows, "
        f"{aws['bname_parent'].nunique():,} unique images."
    )
    return aws


def _ubfai_crop_worker(task: tuple) -> str:
    """Run split_raster for one UBFAI parent image (pickled args; top-level for spawn).

    Mirrors `_detection_crop_worker` but uses `allow_empty=False` so we don't
    explode the crop count with empty tiles from large UBFAI scenes — those
    are not hard negatives, just empty image regions.
    """
    image_path, records = task
    import pandas as pd
    from src import data_processing

    annotation_df = pd.DataFrame.from_records(records)
    data_processing.process_image(
        image_path=image_path,
        annotation_df=annotation_df,
        root_dir=UBFAI_IMAGES,
        save_dir=UBFAI_CROPS,
        patch_size=PATCH_SIZE,
        patch_overlap=PATCH_OVERLAP,
        allow_empty=False,
    )
    return image_path


def _regenerate_ubfai_crops(df: pd.DataFrame):
    """Regenerate per-image UBFAI crops with ProcessPoolExecutor.

    Skips any image whose crop CSV already exists (idempotent for resumes).
    Runs inside a single sbatch allocation — no nested slurm jobs.
    """
    os.makedirs(UBFAI_CROPS, exist_ok=True)
    images = df["image_path"].unique()
    tasks = []
    for image_path in images:
        out_csv = os.path.join(UBFAI_CROPS, image_path.replace(".JPG", ".csv"))
        if os.path.exists(out_csv):
            continue
        ann = df[df["image_path"] == image_path]
        tasks.append((image_path, ann.to_dict("records")))
    if not tasks:
        print("All UBFAI crops already exist; nothing to regenerate.")
        return
    n_workers = min(_detection_crop_parallel_workers(), len(tasks))
    print(
        f"UBFAI regenerate: {len(tasks):,} images to crop, {n_workers} workers"
    )
    n_done = 0
    n_failed = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_ubfai_crop_worker, t) for t in tasks]
        for fut in as_completed(futures):
            try:
                fut.result()
                n_done += 1
            except Exception as e:
                n_failed += 1
                print(f"  failed: {e}")
            if n_done % 500 == 0:
                print(f"  progress: {n_done:,}/{len(tasks):,}")
    print(f"UBFAI regenerate done: {n_done:,} succeeded, {n_failed:,} failed.")


# ---------------------------------------------------------------------------
# Stage 0: Tile labelled frames
# ---------------------------------------------------------------------------


def generate_detection_crops(project: str, cfg):
    """Tile one project's labelled frames into <crops base>/<flight>/.

    A frame is tiled again when its annotation CSV is newer than its tiles, or when it was downloaded more than
    once: older tile CSVs were built from the union of the downloads and can hold boxes the annotator removed.
    Holdout flights of other projects are not tiled: they are scored on full frames
    (scripts/project_finetune.py), and their many empty frames would take ~100 GB of tiles.
    """
    csvs_by_flight = {}
    for f in annotation_csvs(cfg, "train", "validation", "review"):
        csvs_by_flight.setdefault(flight_of(f), []).append(f)
    if project != "gulf":
        csvs_by_flight = {k: v for k, v in csvs_by_flight.items() if k not in set(cfg.project.holdout_flights)}
    print(f"[{project}] Generating detection crops for {len(csvs_by_flight)} flights")

    for flight_name, csvs in sorted(csvs_by_flight.items()):
        index = frame_index(cfg.project.root, flight_name)
        save_dir = os.path.join(_crops_base(project), flight_name)
        downloads = pd.concat(
            [pd.DataFrame({"image_path": pd.read_csv(f)["image_path"].astype(str).map(os.path.basename).unique(),
                           "mtime": os.path.getmtime(f)}) for f in csvs]
        ).groupby("image_path")["mtime"].agg(["max", "size"])
        combined = _normalize_annotation_columns(read_label_studio_csvs(csvs))
        combined["_path"] = combined["image_path"].map(index)
        n_missing = combined.loc[combined["_path"].isna(), "image_path"].nunique()
        if n_missing:
            print(f"  {flight_name}: {n_missing} labelled frames have no imagery on disk")
        combined = combined[combined["_path"].notna()]
        if combined.empty:
            continue

        # Re-key onto (containing dir, basename) so each group has a valid root_dir
        combined["_root"] = combined["_path"].apply(os.path.dirname)
        combined["image_path"] = combined["_path"].apply(os.path.basename)
        combined = combined.drop(columns=["_path"])

        os.makedirs(save_dir, exist_ok=True)
        images_to_refresh = []
        for image_path in combined["image_path"].unique():
            image_stem = os.path.splitext(os.path.basename(image_path))[0]
            crop_csv = os.path.join(save_dir, f"{image_stem}.csv")
            newest, n_downloads = downloads.loc[image_path]
            if not os.path.exists(crop_csv) or n_downloads > 1 or os.path.getmtime(crop_csv) < newest:
                images_to_refresh.append(image_path)
                if os.path.exists(crop_csv):
                    os.remove(crop_csv)

        if not images_to_refresh:
            print(f"  {flight_name}: no images need refresh (all crop CSVs up to date)")
            continue

        combined_refresh = combined[combined["image_path"].isin(images_to_refresh)]
        n_workers = min(_detection_crop_parallel_workers(), len(images_to_refresh))

        # One task per image, carrying the root_dir that image actually lives under.
        tasks = []
        for image_root, group in combined_refresh.groupby("_root"):
            group = group.drop(columns=["_root"])
            for image_path in group["image_path"].unique():
                ann = group[group["image_path"] == image_path]
                tasks.append(
                    (
                        image_root,
                        save_dir,
                        image_path,
                        ann.to_dict("records"),
                        PATCH_SIZE,
                        PATCH_OVERLAP,
                    )
                )

        n_roots = combined_refresh["_root"].nunique()
        if n_workers <= 1:
            for task in tasks:
                _detection_crop_worker(task)
        else:
            print(
                f"  {flight_name}: parallel split_raster "
                f"({len(tasks)} images, {n_roots} root dirs, {n_workers} workers)"
            )
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_detection_crop_worker, t) for t in tasks]
                for fut in as_completed(futures):
                    fut.result()
        print(
            f"  {flight_name}: refreshed {len(images_to_refresh)} images (of "
            f"{combined['image_path'].nunique()} total) -> {save_dir}"
        )

    print("Detection crop generation done.")


# ---------------------------------------------------------------------------
# Stage 2: Pre-workflow annotations (AWS human-curated)
# ---------------------------------------------------------------------------


def process_preworkflow_annotations(
    regenerate_crops: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Crop and label-normalise the pre-workflow human annotations.

    Reads AWS human-curated annotations (Sagemaker private.* jobs only),
    validates image existence, optionally regenerates crops, normalises labels
    (non-biodiversity classes become hard-negative empty markers, actual
    detections become "Object"), and performs an initial 95/5 train/test split
    by parent scene.

    Returns:
        (train, test) DataFrames of crop annotations.
    """
    df = _load_aws_annotations()
    if df.empty:
        raise RuntimeError(
            f"No human annotations found in {AWS_ANNOTATIONS_DIR}"
        )
    print(df.label.value_counts(dropna=False).head(10))

    df["image_path"] = df["bname_parent"] + ".JPG"

    # Remove annotations whose source images are missing
    unique_images = df["image_path"].unique()
    exists_mask = [
        os.path.exists(os.path.join(UBFAI_IMAGES, x)) for x in unique_images
    ]
    print(f"Removing {len(unique_images) - sum(exists_mask)} images that do not exist")
    df = df[df["image_path"].isin(unique_images[exists_mask])]

    # Convert left/top/width/height -> xmin/ymin/xmax/ymax
    df["xmin"] = df["left"]
    df["ymin"] = df["top"]
    df["xmax"] = df["left"] + df["width"]
    df["ymax"] = df["top"] + df["height"]

    os.makedirs(UBFAI_CROPS, exist_ok=True)

    if regenerate_crops:
        _regenerate_ubfai_crops(df)

    # Read all per-image crop CSVs produced by earlier split_raster runs.
    # CRITICAL: skip the top-level output files (train.csv, test.csv,
    # zero_shot.csv, train_max_empty_*.csv, …). Those are PRIOR-RUN outputs
    # written to this same directory; if we slurp them back in, every prior
    # row gets concatenated alongside its species-labeled source row and
    # survives dedup-on-label, producing 2x duplication after the blanket
    # relabel-to-"Object" in stage 3.
    output_basenames = {"train.csv", "test.csv", "zero_shot.csv"}
    def _is_per_image_crop_csv(path: str) -> bool:
        base = os.path.basename(path)
        if base in output_basenames:
            return False
        if base.startswith(("train_", "test_", "zero_shot_")):
            return False
        return True

    crop_csvs = [
        f for f in glob.glob(os.path.join(UBFAI_CROPS, "*.csv"))
        if _is_per_image_crop_csv(f)
    ]
    crop_annotations = pd.concat([pd.read_csv(x) for x in crop_csvs])

    # Preserve the original annotator label before any downstream filtering.
    if "original_label" not in crop_annotations.columns:
        crop_annotations["original_label"] = crop_annotations["label"].astype(str)

    # Deduplicate by (image_path, bbox, label) — empty markers (all-zero bbox)
    # collapse to one row per image; real annotations dedupe identical boxes.
    # NOTE: keep the ORIGINAL labels here (don't filter, don't blanket-relabel
    # to "Object"). Stage 3 splits everything into hard-negative vs positive
    # buckets AFTER concat, using `is_blacklisted_label` on the original
    # labels. If we filtered or relabeled here, the bucket logic would lose
    # the information it needs.
    dedup_subset = [c for c in ("image_path", "xmin", "ymin", "xmax", "ymax", "label")
                    if c in crop_annotations.columns]
    crop_annotations = crop_annotations.drop_duplicates(subset=dedup_subset)

    # 95/5 train/test split by parent scene (group all crops of the same scene together
    # so no parent image straddles the split boundary).
    _CROP_STEM_RE = re.compile(r"^(.+)_\d+\.[^.]+$")

    def _crop_to_parent(path):
        m = _CROP_STEM_RE.match(os.path.basename(str(path)))
        return m.group(1) if m else os.path.splitext(os.path.basename(str(path)))[0]

    crop_annotations = crop_annotations.copy()
    crop_annotations["_parent"] = crop_annotations["image_path"].apply(_crop_to_parent)
    parent_scenes = list(crop_annotations["_parent"].unique())
    random.shuffle(parent_scenes)
    split_idx = int(len(parent_scenes) * 0.95)
    train_parents = set(parent_scenes[:split_idx])
    test_parents = set(parent_scenes[split_idx:])
    train = crop_annotations[crop_annotations["_parent"].isin(train_parents)].drop(columns=["_parent"])
    test = crop_annotations[crop_annotations["_parent"].isin(test_parents)].drop(columns=["_parent"])

    return train, test


# ---------------------------------------------------------------------------
# Stage 1: Workflow annotations (every project)
# ---------------------------------------------------------------------------


def collect_workflow_annotations(projects: list[str], update_labels: bool = True) -> pd.DataFrame:
    """Collect the tiles made from every project's Label Studio annotations.

    Sweeps each project's crops for per-flight CSVs, copies them (and their
    associated crop images) into UBFAI_CROPS so everything lives in one place.
    When update_labels is True (default), always overwrite dest so labels stay current.

    Returns:
        Combined DataFrame of all workflow flight annotations, with `flight` and `project` columns.
    """
    # Keyed by tile CSV name, so a frame labelled in two projects is counted once, with the later project's labels.
    flight_annotations = {}
    # <crops base>/<flight>/<image>.csv. Top-level CSVs are strays from old runs and carry no flight.
    crop_csvs = [(p, f) for p in projects for f in glob.glob(os.path.join(_crops_base(p), "*", "**", "*.csv"), recursive=True)]
    png_lookup = {os.path.basename(x): x for p in projects
                  for x in glob.glob(os.path.join(_crops_base(p), "**", "*.png"), recursive=True)}

    for project, csv_file in crop_csvs:
        flight_name = flight_of(csv_file)
        annotations = pd.read_csv(csv_file)
        annotations["flight"] = flight_name
        annotations["project"] = project
        if "original_label" not in annotations.columns and "label" in annotations.columns:
            annotations["original_label"] = annotations["label"].astype(str)
        # Paths must be basename-only so they resolve under flat UBFAI_CROPS
        annotations["image_path"] = annotations["image_path"].astype(str).apply(
            os.path.basename
        )
        dest_csv = os.path.join(UBFAI_CROPS, os.path.basename(csv_file))

        src_mtime = os.path.getmtime(csv_file)
        dest_exists = os.path.exists(dest_csv)
        dest_older = dest_exists and os.path.getmtime(dest_csv) < src_mtime
        skip = dest_exists and not update_labels and not dest_older

        if skip:
            print(f"Skipping {csv_file}, already exists in {dest_csv}")
            annotations = pd.read_csv(dest_csv)
            annotations["flight"] = flight_name
            annotations["project"] = project
            if "original_label" not in annotations.columns and "label" in annotations.columns:
                annotations["original_label"] = annotations["label"].astype(str)
            annotations["image_path"] = annotations["image_path"].astype(str).apply(
                os.path.basename
            )
        else:
            if dest_older:
                print(f"Overwriting {dest_csv} (source {csv_file} is newer)")
            annotations.to_csv(dest_csv, index=False)
            # Copy associated crop images that aren't already present
            for src in annotations["image_path"].unique():
                src_basename = os.path.basename(src)
                src_path = png_lookup.get(src_basename)
                if src_path is None:
                    print(f"Warning: {src_basename} not found in png_pool, skipping copy")
                    continue
                dst = os.path.join(UBFAI_CROPS, src_basename)
                # A frame tiled again at another patch size reuses tile names; stale pixels would shift its boxes.
                if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src_path):
                    shutil.copy2(src_path, dst)

        flight_annotations[os.path.basename(csv_file)] = annotations

    return pd.concat(flight_annotations.values())


# ---------------------------------------------------------------------------
# Stage 3: Combine sources and create train/test splits
# ---------------------------------------------------------------------------


def create_train_test_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    flight_annotations: pd.DataFrame,
    projects: dict,
    max_test_images: int | None = None,
    max_zeroshot_images: int | None = None,
):
    """Combine pre-workflow and workflow annotations into final train/test splits.

    - Respects existing train/validation/review assignments from the annotation
      directories when splitting workflow data.
    - Excludes every project's holdout_flights from train and test. Gulf's are saved as zero_shot.csv.
    - Keeps empty-image rows in test and zero-shot; limits each to max_test_images
      and max_zeroshot_images unique images. Removes oversized (2000 px) images.
    - Saves train.csv, test.csv, and zero_shot.csv to UBFAI_CROPS.
    """
    # Load flight-level train/val assignments from annotation directories
    # Not plain read_csv: a rejected box would come back as its prefilled species, and a
    # relabelled one under both labels (see read_label_studio_csvs).
    flight_train = pd.concat([read_label_studio_csvs(annotation_csvs(cfg, i))
                              for cfg in projects.values() for i in ("train", "review")])
    flight_val = pd.concat([read_label_studio_csvs(annotation_csvs(cfg, "validation")) for cfg in projects.values()])

    # NOTE: do NOT filter or transform flight_annotations here. The
    # consolidated hard-negative split runs once below (after combined_train /
    # combined_test / combined_zeroshot are built) so AWS-sourced and
    # flight-sourced nuisance labels go through the same logic in one place.

    # Normalise via deepforest read_file
    train = read_file(train.drop(columns="geometry"), root_dir=UBFAI_CROPS)
    test = read_file(test.drop(columns="geometry"), root_dir=UBFAI_CROPS)
    flight_train = read_file(flight_train, root_dir=UBFAI_CROPS)
    flight_val = read_file(flight_val, root_dir=UBFAI_CROPS)

    unique_flights = sorted(flight_annotations.loc[flight_annotations["xmin"] != 0,"flight"].unique())
    zero_shot_flights = set(projects["gulf"].project.holdout_flights)
    missing = zero_shot_flights - set(unique_flights)
    if missing:
        raise ValueError(f"Gulf holdout flights not found in data: {missing}")
    holdout_flights = {f for cfg in projects.values() for f in cfg.project.holdout_flights}
    print(f"Holdout flights: {sorted(holdout_flights)}")

    # Map workflow crop annotations to train/test by matching parent image names
    train_parent_images = [
        os.path.splitext(x)[0] for x in flight_train["image_path"]
    ]
    test_parent_images = [os.path.splitext(x)[0] for x in flight_val["image_path"]]

    flight_annotations["bname_parent"] = flight_annotations["image_path"].apply(
        lambda x: "_".join(x.split("_")[:-1])
    )
    train_flight = flight_annotations[
        flight_annotations["bname_parent"].isin(train_parent_images)
        & ~flight_annotations["flight"].isin(holdout_flights)
    ]
    test_flight = flight_annotations[
        flight_annotations["bname_parent"].isin(test_parent_images)
        & ~flight_annotations["flight"].isin(holdout_flights)
    ]
    zeroshot_flight = flight_annotations[
        flight_annotations["flight"].isin(zero_shot_flights)
    ]

    combined_train = pd.concat([train, train_flight])
    combined_test = pd.concat([test, test_flight])

    # ---- Reconcile train/test/zero-shot at parent level ----
    # Stage 1's random 95/5 split (over UBFAI_CROPS/*.csv) is independent of
    # Stage 3's workflow assignment (annotations/{train,validation,review}/)
    # and the zero-shot flight holdout. Without this pass, the SAME parent's
    # crops can appear in both combined_train and combined_test, and zero-shot
    # flights' crops leak ~95/5 into train/test because Stage 2 copies their
    # per-image CSVs into UBFAI_CROPS and Stage 1 splits everything there
    # without flight awareness.
    def _parent_of(p):
        base = os.path.basename(str(p))
        stem, ext = os.path.splitext(base)
        if ext.lower() == ".png":
            last = stem.rfind("_")
            if last > 0 and stem[last + 1:].isdigit():
                return stem[:last]
            return stem
        return stem

    zs_parents = (
        set(_parent_of(p) for p in zeroshot_flight["image_path"].unique())
        if not zeroshot_flight.empty
        else set()
    )
    zs_parents |= {
        os.path.splitext(os.path.basename(p))[0]
        for cfg in projects.values()
        for f in annotation_csvs(cfg, "train", "validation", "review")
        if flight_of(f) in holdout_flights
        for p in pd.read_csv(f)["image_path"].unique()
    }
    train_flight_parents = set(
        _parent_of(p) for p in flight_train["image_path"].unique()
    )
    test_flight_parents = set(
        _parent_of(p) for p in flight_val["image_path"].unique()
    )

    combined_train = combined_train.copy()
    combined_test = combined_test.copy()
    combined_train["_parent"] = combined_train["image_path"].apply(_parent_of)
    combined_test["_parent"] = combined_test["image_path"].apply(_parent_of)

    before_t, before_v = len(combined_train), len(combined_test)
    # Parent names alone miss zero-shot rows (empty frames are named by
    # timestamp), so also drop by the flight column.
    combined_train = combined_train[
        ~combined_train["_parent"].isin(zs_parents) & ~combined_train["flight"].isin(holdout_flights)
    ]
    combined_test = combined_test[
        ~combined_test["_parent"].isin(zs_parents) & ~combined_test["flight"].isin(holdout_flights)
    ]
    combined_train = combined_train[~combined_train["_parent"].isin(test_flight_parents)]
    # A frame labelled in both Test and Train/Review stays in test; dropping it from each would lose it.
    combined_test = combined_test[~combined_test["_parent"].isin(train_flight_parents - test_flight_parents)]
    overlap_parents = set(combined_train["_parent"]) & set(combined_test["_parent"])
    if overlap_parents:
        print(
            f"[reconcile] dropping {len(overlap_parents):,} parents from test "
            "(no workflow signal, give train precedence)"
        )
        combined_test = combined_test[~combined_test["_parent"].isin(overlap_parents)]

    combined_train = combined_train.drop(columns="_parent")
    combined_test = combined_test.drop(columns="_parent")
    print(
        f"[reconcile] train: {before_t:,} -> {len(combined_train):,} rows | "
        f"test: {before_v:,} -> {len(combined_test):,} rows | "
        f"zs_parents={len(zs_parents):,} "
        f"train_flight_parents={len(train_flight_parents):,} "
        f"test_flight_parents={len(test_flight_parents):,}"
    )

    # NOTE: do NOT dedup on (image_path, bbox, label) here. Stage 3 later
    # blanket-relabels every surviving row to "Object", so a species-labeled
    # row and a previously-"Object"-labeled twin at the same bbox would
    # survive a label-aware dedup and only become duplicates AFTER the
    # relabel. The consolidated post-relabel dedup below catches those.

    # ---- Hard-negative bucket split (consolidated) ----
    # All rows whose label is in NON_BIODIVERSITY_LABELS (Buoy, Algae, Boat,
    # Tree, Artificial, Unknown/Other, FalsePositive) or is a stray numeric
    # become zero-bbox empty markers (hard negatives). Everything else keeps
    # its bbox and gets relabeled "Object" below.
    from src.data_processing import is_blacklisted_label, nuisance_to_hard_negative
    for name, df in (("train", combined_train), ("test", combined_test)):
        if df.empty or "label" not in df.columns:
            continue
        mask = df["label"].apply(is_blacklisted_label)
        print(f"\n[{name}] Hard-negative bucket ({int(mask.sum()):,} rows) — label counts:")
        print(df.loc[mask, "label"].value_counts(dropna=False).head(20).to_string())
        print(f"[{name}] Positive Object bucket ({int((~mask).sum()):,} rows) — label counts:")
        print(df.loc[~mask, "label"].value_counts(dropna=False).head(25).to_string())
    combined_train = nuisance_to_hard_negative(combined_train, source="prepare_USGS/stage3/train")
    combined_test  = nuisance_to_hard_negative(combined_test,  source="prepare_USGS/stage3/test")

    # Mark empty images (zeroed coords); keep them in test and zero-shot
    combined_train["empty_image"] = (
        (combined_train["xmin"] == 0)
        & (combined_train["xmax"] == 0)
        & (combined_train["ymin"] == 0)
        & (combined_train["ymax"] == 0)
    )
    combined_test["empty_image"] = (
        (combined_test["xmin"] == 0)
        & (combined_test["xmax"] == 0)
        & (combined_test["ymin"] == 0)
        & (combined_test["ymax"] == 0)
    )

    # Blanket-relabel surviving positive rows to "Object" for the single-class
    # detector. nuisance_to_hard_negative already set hard-negative rows to
    # "Object" (with bbox=0); this catches the species-level labels.
    # Stash the original label first so it survives the relabel for debugging.
    for df in (combined_train, combined_test):
        if "original_label" not in df.columns:
            df["original_label"] = df["label"].astype(str)
    combined_train["label"] = "Object"
    combined_test["label"] = "Object"

    # Final dedup AFTER relabel — collapses (a) species + prior-"Object" twins
    # at the same bbox and (b) multiple nuisance-derived empty markers per
    # image. Keep the first occurrence so original_label stays informative.
    dedup_subset = ["image_path", "xmin", "ymin", "xmax", "ymax", "label"]
    for name in ("train", "test"):
        df = combined_train if name == "train" else combined_test
        before = len(df)
        df = df.drop_duplicates(subset=dedup_subset, keep="first")
        n_dropped = before - len(df)
        if n_dropped:
            print(
                f"[prepare_USGS:{name}] post-relabel dedup dropped {n_dropped:,} "
                f"duplicate rows ({before:,} -> {len(df):,})"
            )
        if name == "train":
            combined_train = df
        else:
            combined_test = df

    # Remove oversized (2000 px wide) images from the test set
    oversized = [
        x
        for x in combined_test.image_path.unique()
        if PIL.Image.open(os.path.join(UBFAI_CROPS, x)).size[0] == 2000
    ]
    print(f"Number of size 2000 images in test set: {len(oversized)}")
    combined_test = combined_test[~combined_test.image_path.isin(oversized)]

    # Optionally limit test to max_test_images unique images
    if max_test_images is not None:
        test_images = combined_test.image_path.unique().tolist()
        keep_test = set(random.sample(test_images, min(max_test_images, len(test_images))))
        combined_test = combined_test[combined_test.image_path.isin(keep_test)]

    # Drop geometry column and use read_file to recreate for all
    combined_train.drop(columns="geometry", inplace=True)
    combined_test.drop(columns="geometry", inplace=True)
    combined_train = read_file(combined_train, root_dir=UBFAI_CROPS)
    combined_test = read_file(combined_test, root_dir=UBFAI_CROPS)

    # Build zero-shot set (keep empty images; label, drop oversized, limit to max_zeroshot_images)
    if not zeroshot_flight.empty:
        combined_zeroshot = zeroshot_flight.copy()
        combined_zeroshot["empty_image"] = (
            (combined_zeroshot["xmin"] == 0)
            & (combined_zeroshot["xmax"] == 0)
            & (combined_zeroshot["ymin"] == 0)
            & (combined_zeroshot["ymax"] == 0)
        )
        combined_zeroshot["label"] = "Object"
        oversized_zs = [
            x
            for x in combined_zeroshot.image_path.unique()
            if os.path.exists(os.path.join(UBFAI_CROPS, x))
            and PIL.Image.open(os.path.join(UBFAI_CROPS, x)).size[0] == 2000
        ]
        combined_zeroshot = combined_zeroshot[~combined_zeroshot.image_path.isin(oversized_zs)]
        # Always keep all images that contain at least one object; only subsample empty images
        per_image_empty_zs = combined_zeroshot.groupby("image_path")["empty_image"].all()
        object_zs_images = set(per_image_empty_zs[~per_image_empty_zs].index)
        empty_zs_images = list(per_image_empty_zs[per_image_empty_zs].index)
        if max_zeroshot_images is None:
            keep_empty_zs = set(empty_zs_images)
        else:
            n_keep_empty = max(0, max_zeroshot_images - len(object_zs_images))
            keep_empty_zs = set(random.sample(empty_zs_images, min(n_keep_empty, len(empty_zs_images))))
        keep_zs = object_zs_images | keep_empty_zs
        combined_zeroshot = combined_zeroshot[combined_zeroshot.image_path.isin(keep_zs)]
        print(f"Zero-shot: {len(object_zs_images)} object images + {len(keep_empty_zs)} empty images = {len(keep_zs)} total")
        if "geometry" in combined_zeroshot.columns:
            combined_zeroshot.drop(columns="geometry", inplace=True)
        combined_zeroshot = read_file(combined_zeroshot, root_dir=UBFAI_CROPS)
        zeroshot_path = os.path.join(UBFAI_CROPS, "zero_shot.csv")
        combined_zeroshot.to_csv(zeroshot_path, index=False)
        print(f"Saved zero_shot ({len(combined_zeroshot)} rows) to {zeroshot_path}")
    else:
        print("No zero-shot flights; skipping zero_shot.csv")

    # Rows without a project are the pre-workflow UBFAI annotations and Gulf tiles collected before the column.
    for df in (combined_train, combined_test):
        df["project"] = df["project"].fillna("gulf")

    # Save all splits
    combined_train.to_csv(os.path.join(UBFAI_CROPS, "train.csv"), index=False)
    combined_test.to_csv(os.path.join(UBFAI_CROPS, "test.csv"), index=False)
    cap_empty_images(combined_train, 0.10).to_csv(os.path.join(UBFAI_CROPS, "train_max_empty_0_10.csv"), index=False)
    cap_empty_images(combined_test, 0.25).to_csv(os.path.join(UBFAI_CROPS, "test_max_empty_0_25.csv"), index=False)
    print(
        f"Saved train ({len(combined_train)} rows), "
        f"test ({len(combined_test)} rows) to {UBFAI_CROPS}"
    )
    return combined_train, combined_test


def label_coverage(projects: dict, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled frame: project, flight, frame and where it ended up (train, test, holdout, unused)."""
    frames = pd.concat([
        pd.DataFrame({"project": name, "flight": flight_of(f),
                      "frame": pd.read_csv(f)["image_path"].astype(str).map(os.path.basename).unique()})
        for name, cfg in projects.items() for f in annotation_csvs(cfg, "train", "validation", "review")
    ]).drop_duplicates(["project", "frame"])
    stem = frames["frame"].map(lambda x: os.path.splitext(x)[0])
    parents = {k: set(df["image_path"].str.replace(r"_\d+\.png$", "", regex=True)) for k, df in (("train", train), ("test", test))}
    holdout = [f in set(projects[p].project.holdout_flights) for p, f in zip(frames["project"], frames["flight"])]
    frames["used_in"] = np.select([holdout, stem.isin(parents["train"]), stem.isin(parents["test"])],
                                  ["holdout", "train", "test"], "unused")
    return frames


def back_up_splits() -> str:
    """Copy the current split files to training/splits/<time>/: /blue has no snapshots."""
    backup = os.path.join(TRAINING_BASE, "splits", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(backup)
    for name in ("train.csv", "test.csv", "zero_shot.csv", "train_max_empty_0_10.csv", "test_max_empty_0_25.csv"):
        if os.path.exists(os.path.join(UBFAI_CROPS, name)):
            shutil.copy2(os.path.join(UBFAI_CROPS, name), backup)
    print(f"Previous split files copied to {backup}")
    return backup


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def apply_dolphin_review(df: pd.DataFrame, min_iou: float = 0.5) -> pd.DataFrame:
    """Overwrite family-rank dolphin labels with the species picked in the dolphin review.

    The review project (LS "BOEM - Dolphin Species Review") holds the crops themselves, so a
    reviewed box is matched back to a crop-CSV row by image_path + IoU (annotators sometimes
    nudged the box). Slash labels ("A/B") are skipped: normalize_label would collapse them
    into a confident species. Single-word replies (Laridae, Aves, ...) are kept; the
    two-word filter downstream then drops the box instead of leaving it a dolphin.
    """
    reviewed = read_label_studio_csvs(glob.glob(os.path.join(ANNOTATIONS_BASE, "dolphin_review", "*", "*.csv")))
    df = df.reset_index(drop=True)
    box = ["xmin", "ymin", "xmax", "ymax"]
    reviewed = reviewed[reviewed.label.map(lambda x: "/" not in str(x) or is_blacklisted_label(x))]
    rows = df.index[df.label.astype(str).str.strip().isin(DOLPHIN_FAMILY_LABELS)]
    cand = df.loc[rows, ["image_path", *box]].reset_index().merge(
        reviewed[["image_path", *box, "label"]], on="image_path", suffixes=("", "_r")
    )
    iw = np.minimum(cand.xmax, cand.xmax_r) - np.maximum(cand.xmin, cand.xmin_r)
    ih = np.minimum(cand.ymax, cand.ymax_r) - np.maximum(cand.ymin, cand.ymin_r)
    inter = iw.clip(lower=0) * ih.clip(lower=0)
    area = lambda s: (cand[f"xmax{s}"] - cand[f"xmin{s}"]) * (cand[f"ymax{s}"] - cand[f"ymin{s}"])
    cand["iou"] = inter / (area("") + area("_r") - inter)
    best = cand[cand.iou >= min_iou].sort_values("iou").drop_duplicates("index", keep="last").set_index("index")
    df.loc[best.index, "label"] = best["label"]
    print(f"dolphin review: {len(best)}/{len(rows)} family-rank boxes relabelled")
    print(best["label"].value_counts().to_string())
    return df


def main():
    args = parse_args()
    set_seed(args.seed)
    projects = load_projects()
    backup = back_up_splits()

    # Stage 0: tile new labels
    if not args.no_generate_detection_crops:
        for project, cfg in projects.items():
            generate_detection_crops(project, cfg)

    # Stage 1: collect them. Before stage 2, which reads the collected CSVs back: the other way round it would
    # read the previous labels of a frame that was just labelled again, and train on both.
    flight_annotations = collect_workflow_annotations(list(projects), update_labels=not args.no_update_labels)

    # Stage 2: every tile CSV, with the pre-workflow annotations
    train, test = process_preworkflow_annotations(regenerate_crops=args.regenerate_crops)

    train, test, flight_annotations = (apply_dolphin_review(d) for d in (train, test, flight_annotations))

    # Stage 3: combine everything and produce final train/test splits
    train, test = create_train_test_split(
        train,
        test,
        flight_annotations,
        projects,
        max_test_images=args.max_test_images,
        max_zeroshot_images=args.max_zeroshot_images,
    )

    frames = label_coverage(projects, train, test)
    print("\nLabelled frames by project:")
    print(frames.pivot_table(index="project", columns="used_in", values="frame", aggfunc="count", fill_value=0).to_string())
    frames[frames["used_in"] == "unused"].to_csv(os.path.join(backup, "unused_frames.csv"), index=False)
    print(f"Unused frames listed in {backup}/unused_frames.csv")


if __name__ == "__main__":
    main()
