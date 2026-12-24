"""src/sources.py on a disk project: choosing and staging a batch, and retain(), which deletes frames."""
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from src import sources


def _project(root: Path, retention: str = "delete_empties"):
    return OmegaConf.create({"name": "t", "root": str(root), "source": "disk", "retention": retention})


def _flight(root: Path, name: str, n: int) -> Path:
    folder = root / "imagery" / name
    folder.mkdir(parents=True)
    for i in range(n):
        (folder / f"{name}_{i:03d}.JPG").write_bytes(b"x" * (i + 1))
    return folder


def _cache(image_dir: Path, scores: dict[str, float], predicted: list[str]):
    cache = image_dir / ".prediction_cache"
    cache.mkdir()
    pd.DataFrame({"image_path": list(scores), "score": list(scores.values())}).to_csv(cache / "pool_predictions.csv", index=False)
    (cache / "predicted_frames.txt").write_text("\n".join(predicted))
    (cache / "detection_checkpoint.txt").write_text("det.ckpt")


def test_stage_whole_folder_in_place_and_subset_as_symlinks(tmp_path):
    project = _project(tmp_path)
    folder = _flight(tmp_path, "f1", 5)
    frames = sources.list_frames(project, "f1")
    assert len(frames) == 5 and frames.bytes.sum() == 15
    assert sources.stage(project, sources.choose(project, frames), "all") == folder

    subset = sources.stage(project, sources.choose(project, frames, n=2), "two")
    assert subset == tmp_path / "batches" / "two"
    assert len(list(subset.iterdir())) == 2 and all(p.is_symlink() for p in subset.iterdir())


def test_retain_deletes_only_predicted_unannotated_empties(tmp_path):
    project = _project(tmp_path)
    folder = _flight(tmp_path, "f1", 4)
    frames = sorted(str(p) for p in folder.iterdir())
    hit, empty, annotated, unscored = frames
    _cache(folder, {Path(hit).name: 0.9, Path(unscored).name: 0.2}, [hit, empty, unscored])

    manifest = sources.retain(project, str(folder), gate=0.65, annotated={Path(annotated).name}, audit_frac=0)
    assert set(manifest[manifest.decision == "deleted"].frame) == {empty, unscored}
    assert sorted(str(p) for p in folder.iterdir() if p.is_file()) == [hit, annotated]
    assert len(list((tmp_path / "deletions").glob("*.csv"))) == 1


def test_retain_refuses_without_full_coverage_or_any_box(tmp_path):
    project = _project(tmp_path)
    folder = _flight(tmp_path, "f1", 3)
    frames = sorted(str(p) for p in folder.iterdir())
    _cache(folder, {Path(frames[0]).name: 0.9}, frames[:2])
    with pytest.raises(AssertionError, match="not predicted"):
        sources.retain(project, str(folder), gate=0.65, annotated=set(), audit_frac=0)
    (folder / ".prediction_cache" / "predicted_frames.txt").write_text("\n".join(frames))
    with pytest.raises(AssertionError, match="no box"):
        sources.retain(project, str(folder), gate=0.95, annotated=set(), audit_frac=0)
    assert len(list(folder.glob("*.JPG"))) == 3


def test_retain_on_a_symlinked_batch_deletes_the_frame(tmp_path):
    project = _project(tmp_path)
    folder = _flight(tmp_path, "f1", 3)
    batch = sources.stage(project, sources.list_frames(project, "f1").iloc[:2], "b")
    linked = sorted(str(p) for p in batch.iterdir())
    _cache(batch, {Path(linked[0]).name: 0.9}, linked)
    sources.retain(project, str(batch), gate=0.65, annotated=set(), audit_frac=0)
    assert not (folder / Path(linked[1]).name).exists() and not Path(linked[1]).is_symlink()
    assert (folder / Path(linked[0]).name).exists()


def test_keep_deletes_nothing(tmp_path):
    folder = _flight(tmp_path, "f1", 2)
    assert sources.retain(_project(tmp_path, "keep"), str(folder), gate=0.65, annotated=set(), audit_frac=0) is None
    assert len(list(folder.iterdir())) == 2
