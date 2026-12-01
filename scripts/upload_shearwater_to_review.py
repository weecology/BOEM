"""Upload every putative shearwater -- human-labeled or model-predicted, any rank -- to a
dedicated Label Studio project ("shearwater_review", boem_conf/annotation/label_studio.yaml).

"Shearwater" matches Puffinus / Ardenna / Calonectris / Procellariidae / Procellariiformes,
including the slash labels ("Calonectris/Puffinus diomedea/gravis") and the
normalize_label artifact "Calonectris Puffinus". Family/order rows are included on purpose:
they are where annotators stopped short of a shearwater species.

Sources, each image becoming one task with ALL its boxes pre-drawn (a frame uploaded with
only its shearwater boxes would come back looking like it has no other animals):
  1. UBFAI crop CSVs (training/crops): crops whose human `label` or classifier `model_label`
     is a shearwater taxon.
  2. Label Studio annotation CSVs (annotations/**): frames whose human `label` or recorded
     `model_label` is a shearwater taxon. Boxes come from the newest CSV for that frame.
  3. Prediction caches (imagery/<flight>/.full_flight_predictions.csv or
     .prediction_cache/pool_predictions.csv): frames where cropmodel_label or any
     hcast_{species,genus,family} is a shearwater taxon, boxes gated at predict.min_score.
     Frames already covered by (2) are taken from the human annotation instead.

Taxonomy is pre-filled with the human label where one exists (never overwritten by the
model), else the model label. The per-task summary shows both, so annotators can see why
a frame is here.

Usage:
    uv run python scripts/upload_shearwater_to_review.py --dry-run
    uv run python scripts/upload_shearwater_to_review.py
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from hydra import compose, initialize_config_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import label_studio as ls_mod
from src.label_studio import get_api_key

BOEM = "/blue/ewhite/b.weinstein/BOEM"
CROPS_DIR = f"{BOEM}/training/crops"
ANNOTATIONS_DIR = f"{BOEM}/annotations"
IMAGERY_DIR = f"{BOEM}/imagery"
# Where full frames live (first hit wins).
FRAME_ROOTS = [IMAGERY_DIR, f"{BOEM}/screened_images", f"{BOEM}/neaq", f"{BOEM}/UBFAI Data Collection"]
SHEARWATER = r"Puffinus|Ardenna|Calonectris|Procellari|[Ss]hearwater"
EXCLUDE_CROP_CSV = {"train.csv", "test.csv", "zero_shot.csv"}
BOX = ["xmin", "ymin", "xmax", "ymax"]


def is_shearwater(s: pd.Series) -> pd.Series:
    return s.astype(str).str.contains(SHEARWATER, regex=True, na=False)


def _read_hits(path: str, cols: tuple[str, ...]) -> pd.DataFrame | None:
    """Return every row of `path` belonging to an image with a shearwater in any of `cols`."""
    df = pd.read_csv(path, low_memory=False)
    present = [c for c in cols if c in df.columns]
    if not present or "image_path" not in df.columns:
        return None
    hit = pd.concat([is_shearwater(df[c]) for c in present], axis=1).any(axis=1)
    if not hit.any():
        return None
    df = df[df["image_path"].isin(df.loc[hit, "image_path"])].copy()
    df["_src"] = path
    return df


def _scan(paths: list[str], cols: tuple[str, ...]) -> pd.DataFrame:
    with ProcessPoolExecutor(16) as ex:
        frames = [f for f in ex.map(_read_hits, paths, [cols] * len(paths), chunksize=200) if f is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def real_boxes(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["xmax"] > df["xmin"]) & (df["ymax"] > df["ymin"])]


def load_crops() -> pd.DataFrame:
    paths = [p for p in glob.glob(f"{CROPS_DIR}/*.csv")
             if os.path.basename(p) not in EXCLUDE_CROP_CSV and not os.path.basename(p).startswith("train_max_empty_")]
    df = real_boxes(_scan(paths, ("label", "model_label")))
    df = df.drop_duplicates(subset=["image_path", *BOX, "label"])
    return df.assign(
        human_label=df["label"].astype(str),
        model_label=df.get("model_label"),
        score=float("nan"),
        flight="crops",
        image_file=CROPS_DIR + "/" + df["image_path"].map(os.path.basename),
        source="human_crop",
    )


def load_ls_annotations() -> pd.DataFrame:
    paths = [p for p in glob.glob(f"{ANNOTATIONS_DIR}/**/*.csv", recursive=True)
             if os.path.basename(p) != "all_annotations.csv"]
    df = real_boxes(_scan(paths, ("label", "model_label")))
    df["image_path"] = df["image_path"].map(os.path.basename)
    # A frame re-downloaded several times keeps only its newest CSV (filenames are timestamps).
    newest = df.groupby("image_path")["_src"].transform(lambda s: max(s, key=os.path.basename))
    df = df[df["_src"] == newest].drop_duplicates(subset=["image_path", *BOX, "label"])
    return df.assign(
        human_label=df["label"].astype(str),
        model_label=df.get("model_label"),
        score=float("nan"),
        flight=df["flight_name"].astype(str),
        source="human_frame",
    )


def load_predictions(min_score: float) -> pd.DataFrame:
    paths = glob.glob(f"{IMAGERY_DIR}/*/.full_flight_predictions.csv") + \
        glob.glob(f"{IMAGERY_DIR}/*/.prediction_cache/pool_predictions.csv")
    df = _scan(paths, ("cropmodel_label", "hcast_species", "hcast_genus", "hcast_family"))
    df = real_boxes(df[df["score"] >= min_score]).copy()
    df["image_path"] = df["image_path"].map(os.path.basename)
    # Prefer the full-flight cache when a frame is in both.
    df["_rank"] = df["_src"].str.endswith(".full_flight_predictions.csv").map({True: 0, False: 1})
    keep = df.groupby("image_path")["_rank"].transform("min")
    df = df[df["_rank"] == keep].drop_duplicates(subset=["image_path", *BOX])
    # A box whose flat label isn't a shearwater but whose H-CAST call is gets the H-CAST label.
    hcast = df[["hcast_species", "hcast_genus", "hcast_family"]].astype(str)
    hcast_sw = hcast.where(hcast.apply(is_shearwater)).bfill(axis=1).iloc[:, 0]
    model = df["cropmodel_label"].where(is_shearwater(df["cropmodel_label"]) | hcast_sw.isna(), hcast_sw)
    return df.assign(
        human_label=None,
        model_label=model,
        flight=df["_src"].map(lambda p: Path(p).relative_to(IMAGERY_DIR).parts[0]),
        source="prediction",
    )


def locate_frames(basenames: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for root in FRAME_ROOTS:
        for dirpath, _, files in os.walk(root):
            for f in basenames.intersection(files) - found.keys():
                found[f] = os.path.join(dirpath, f)
    return found


def summary(df: pd.DataFrame, species_to_genus=None) -> str:
    """Per-box line: human label, model label and detection score, so annotators see why the frame is here."""
    if df is None or df.empty:
        return "No boxes for this image."
    lines = []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        parts = [f"Box {i}:"]
        if pd.notna(r.get("human_label")):
            parts.append(f"human={r['human_label']}")
        if pd.notna(r.get("model_label")):
            parts.append(f"model={r['model_label']}")
        if pd.notna(r.get("score")):
            parts.append(f"det_score={r['score']:.2f}")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--staging-dir", required=True, help="Empty dir for per-flight symlinks to full frames.")
    p.add_argument("--manifest", help="Write the box table that would be uploaded to this CSV.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--import-chunk-size", type=int, default=5)
    args = p.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "boem_conf"), version_base=None):
        cfg = compose(config_name="boem_config")
    ls_cfg = cfg.annotation.label_studio
    project_name = ls_cfg.instances.shearwater_review.project_name

    crops = load_crops()
    frames = load_ls_annotations()
    preds = load_predictions(cfg.predict.min_score)
    # One task per image; Label Studio review labels are newer than the UBFAI crop labels.
    crops = crops[~crops["image_path"].map(os.path.basename).isin(frames["image_path"])]
    preds = preds[~preds["image_path"].isin(frames["image_path"])]
    for name, d in [("human crops", crops), ("human frames", frames), ("prediction frames", preds)]:
        print(f"{name}: {d['image_path'].nunique()} images, {len(d)} boxes")

    paths = locate_frames(set(frames["image_path"]) | set(preds["image_path"]))
    # Crops re-reviewed in Label Studio (e.g. the dolphin project) live with the other crops.
    paths.update({b: f"{CROPS_DIR}/{b}" for b in frames["image_path"] if os.path.isfile(f"{CROPS_DIR}/{b}")})
    full = pd.concat([frames, preds], ignore_index=True)
    missing = sorted(set(full["image_path"]) - paths.keys())
    if missing:
        print(f"Skipping {len(missing)} frames not on disk: {missing}")
    full = full[full["image_path"].isin(paths.keys())]
    full["image_file"] = full["image_path"].map(paths)

    boxes = pd.concat([crops, full], ignore_index=True)
    boxes = boxes[boxes["image_file"].map(os.path.isfile)]
    boxes["cropmodel_label"] = boxes["human_label"].fillna(boxes["model_label"]).fillna("Object")
    boxes["label"] = boxes["human_label"].eq("FalsePositive").map({True: "FalsePositive", False: "Object"})
    boxes["cropmodel_score"] = float("nan")
    boxes["comet_id"] = "shearwater_review_" + boxes["source"]
    boxes["putative"] = is_shearwater(boxes["human_label"]) | is_shearwater(boxes["model_label"])

    tasks = boxes.groupby("image_file").agg(flight=("flight", "first"), source=("source", "first"),
                                            n_putative=("putative", "sum"))
    print(f"\nTotal: {len(tasks)} tasks, {len(boxes)} boxes ({int(boxes['putative'].sum())} putative shearwater) "
          f"-> '{project_name}'")
    print(tasks["source"].value_counts().to_string())
    print(boxes.loc[boxes["putative"], "cropmodel_label"].value_counts().to_string())
    if args.manifest:
        boxes.drop(columns=[c for c in boxes.columns if c.startswith("_")]).to_csv(args.manifest, index=False)
    if args.dry_run:
        return

    os.environ["LABEL_STUDIO_API_KEY"] = get_api_key()
    ls_mod.format_prediction_summary_for_task = summary
    sftp = ls_mod.create_sftp_client(user=cfg.server.user, host=cfg.server.host, key_filename=cfg.server.key_filename)
    staging = Path(args.staging_dir)

    for flight, group in boxes.groupby("flight"):
        if flight == "crops":
            local_dir = Path(CROPS_DIR)
        else:
            # import_image_tasks takes flight_name from the parent dir and opens local_dir/basename.
            local_dir = staging / flight
            local_dir.mkdir(parents=True, exist_ok=True)
            for f in group["image_file"].unique():
                link = local_dir / os.path.basename(f)
                if not link.exists():
                    link.symlink_to(f)
        images = [str(local_dir / os.path.basename(f)) for f in sorted(group["image_file"].unique())]
        pre = {b: g.assign(image_path=b) for b, g in group.groupby(group["image_file"].map(os.path.basename))}
        print(f"Uploading {flight}: {len(images)} images")
        ls_mod.upload_to_label_studio(
            images=images, sftp_client=sftp, url=ls_cfg.url, project_name=project_name,
            images_to_annotate_dir=str(local_dir), folder_name=ls_cfg.folder_name,
            preannotations=pre, import_chunk_size=args.import_chunk_size,
        )
    print(f"Uploaded {len(tasks)} tasks to '{project_name}'.")


if __name__ == "__main__":
    main()
