"""Every project's human labels, for the training scripts (combined and per project)."""
import glob
import os
from pathlib import Path

from src.label_studio import load_project_config

NEAQ_BASE = "/blue/ewhite/b.weinstein/BOEM/neaq"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def load_projects() -> dict:
    """{name: config} of every project in boem_conf/project/. Gulf first: a frame labelled again in another
    project takes that project's labels."""
    names = {p.stem for p in (Path(__file__).parents[1] / "boem_conf" / "project").glob("*.yaml")}
    return {name: load_project_config(name) for name in ["gulf", *sorted(names - {"gulf"})]}


def annotation_csvs(cfg, *instances: str) -> list[str]:
    """Annotation CSVs (<csv_dir>/<flight>/*.csv) of a project's train / validation / review instances."""
    dirs = cfg.annotation.label_studio.instances
    return [f for i in instances for f in sorted(glob.glob(os.path.join(dirs[i].csv_dir, "*", "*.csv")))]


def flight_of(csv_file: str) -> str:
    return os.path.basename(os.path.dirname(csv_file))


def frame_index(root: str, flight_name: str) -> dict[str, str]:
    """Map basename -> path for a flight's frames, wherever the project keeps them.

    neaq frames are nested <date>/<camera dir>/ and the camera dir is what Label Studio records as flight_name,
    so one flight_name spans many date dirs. Basenames carry the capture date, so they stay unique. Some neaq
    frames were labelled as part of the Gulf survey, hence the lookup there for every project.
    """
    flight = glob.escape(flight_name)
    dirs = [os.path.join(root, d, flight_name) for d in ("imagery", "screened_images", "batches")]
    dirs += sorted(d for base in (root, NEAQ_BASE) for d in glob.glob(os.path.join(base, "[0-9]*", flight)))
    index = {}
    for d in filter(os.path.isdir, dirs):
        for name in os.listdir(d):
            if name.lower().endswith(IMAGE_SUFFIXES):
                index.setdefault(name, os.path.join(d, name))
    return index
