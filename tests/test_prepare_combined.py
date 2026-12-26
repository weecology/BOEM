"""Combined training set (scripts/prepare_USGS.py): every project's labels reach it, holdout flights never do."""
import glob

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from PIL import Image

from scripts import prepare_USGS as prep
from src import project_labels


def _label(root, instance, flight, frame, rows, stamp="20260101_000000", imagery="imagery"):
    (root / imagery / flight).mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(0).integers(0, 255, (1000, 2000, 3), dtype=np.uint8)
    Image.fromarray(noise).save(root / imagery / flight / frame)
    csv_dir = root / "annotations" / instance / flight
    csv_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(zip(["xmin", "ymin", "xmax", "ymax", "label"], r), image_path=frame) for r in rows]).to_csv(
        csv_dir / f"{stamp}.csv", index=False)


def _project(name, root, holdout):
    instances = {i: {"csv_dir": f"{root}/annotations/{i}"} for i in ("train", "validation", "review")}
    return OmegaConf.create({"project": {"name": name, "root": str(root), "holdout_flights": holdout},
                             "annotation": {"label_studio": {"instances": instances}}})


@pytest.fixture
def projects(tmp_path, monkeypatch):
    gulf, polar, neaq = tmp_path / "gulf", tmp_path / "polar", tmp_path / "neaq"
    monkeypatch.setenv("PREPARE_USGS_CROP_WORKERS", "1")
    monkeypatch.setattr(project_labels, "NEAQ_BASE", str(neaq))
    monkeypatch.setattr(prep, "DETECTION_CROPS_BASE", str(gulf / "detection/crops"))
    monkeypatch.setattr(prep, "PROJECT_CROPS_BASE", str(tmp_path / "training/project_crops"))
    monkeypatch.setattr(prep, "UBFAI_CROPS", str(tmp_path / "training/crops"))
    (tmp_path / "training/crops").mkdir(parents=True)

    bird = [100, 100, 150, 150, "Larus argentatus"]
    _label(gulf, "train", "g1", "g1_a.jpg", [bird, [300, 300, 340, 340, "Larus argentatus"]])
    _label(gulf, "train", "g1", "g1_a.jpg", [bird], stamp="20260102_000000")
    _label(gulf, "validation", "g2", "g2_a.jpg", [bird])
    _label(gulf, "review", "g2", "g2_a.jpg", [bird])   # a frame in both Test and Review counts as Test
    _label(gulf, "train", "g_holdout", "g_holdout_a.jpg", [bird])
    _label(polar, "train", "p1", "p1_a.b_rgb.jpg", [[200, 200, 400, 400, "Balaena mysticetus"]])
    _label(polar, "review", "p_holdout", "p_holdout_a.jpg", [bird])
    _label(neaq, "train", "Belly camera", "NEAQ_1.JPG", [bird], imagery="2022.02.24")
    return {"gulf": _project("gulf", gulf, ["g_holdout"]), "polar": _project("polar", polar, ["p_holdout"]),
            "neaq": _project("neaq", neaq, [])}


def test_every_project_flows_in_and_holdouts_stay_out(projects):
    for name, cfg in projects.items():
        prep.generate_detection_crops(name, cfg)
    tiles = prep.collect_workflow_annotations(list(projects))
    # Stage 2 re-reads every collected CSV without knowing the flight split, holdouts included.
    pool = pd.concat(pd.read_csv(f) for f in glob.glob(f"{prep.UBFAI_CROPS}/*.csv"))
    train, test = prep.create_train_test_split(pool, pool, tiles, projects)

    boxes = train[~train["empty_image"]]
    assert boxes.groupby("project").size().to_dict() == {"gulf": 1, "polar": 1, "neaq": 1}
    assert not set(train["flight"]) & {"g_holdout", "p_holdout", "g2"}
    assert set(test["flight"]) == {"g2"}
    assert set(pd.read_csv(f"{prep.UBFAI_CROPS}/zero_shot.csv")["flight"]) == {"g_holdout"}

    used = prep.label_coverage(projects, train, test).set_index("frame")["used_in"].to_dict()
    assert used == {"g1_a.jpg": "train", "g2_a.jpg": "test", "g_holdout_a.jpg": "holdout", "p1_a.b_rgb.jpg": "train",
                    "p_holdout_a.jpg": "holdout", "NEAQ_1.JPG": "train"}


def test_real_projects_name_their_holdouts():
    projects = prep.load_projects()
    assert list(projects)[0] == "gulf" and {"arctic", "neaq"} <= set(projects)
    assert len(projects["gulf"].project.holdout_flights) == 2 and len(projects["arctic"].project.holdout_flights) == 8
