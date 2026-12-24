"""Where a project's frames come from: list them, choose a batch, stage it as a local folder, and after
prediction keep or delete the empty ones.

Disk and Globus differ only in stage(). Disk frames are used where they are (a chosen subset is symlinked
into one folder); Globus frames are transferred after they are chosen. For Globus projects
<root>/ledger.csv records every frame ever pulled, kept or deleted, so none is pulled twice.

The pipeline reads one flat folder (image_dir), so a staged batch is always <root>/batches/<batch>/.
"""
import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff"}  # matches src/pipeline.py _IMAGE_EXTS
HIPERGATOR = "5dbaf795-8a7e-4dca-91aa-6e10d610c2b3"  # UFRC HiPerGator mapped collection
LEDGER_COLS = ["source_path", "local_path", "bytes", "status", "batch", "updated"]
MAX_DELETE_FRAC = 0.99


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _globus(*args: str) -> str:
    return subprocess.run(["globus", *args], check=True, capture_output=True, text=True).stdout


def ledger_path(project) -> Path:
    return Path(project.root) / "ledger.csv"


def load_ledger(project) -> pd.DataFrame:
    path = ledger_path(project)
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=LEDGER_COLS)


def save_ledger(project, ledger: pd.DataFrame) -> None:
    path = ledger_path(project)
    tmp = path.with_suffix(".tmp")
    ledger[LEDGER_COLS].sort_values("source_path").to_csv(tmp, index=False)
    tmp.replace(path)


def list_frames(project, folder: str = "") -> pd.DataFrame:
    """Every frame under `folder` of the project's source, recursively: columns source_path, bytes.
    Disk lists <root>/imagery/<folder>; Globus lists <globus.path>/<folder> without transferring anything."""
    if project.source == "disk":
        base = Path(project.root) / "imagery" / folder
        paths = sorted(p for p in base.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        return pd.DataFrame({"source_path": [str(p) for p in paths], "bytes": [p.stat().st_size for p in paths]})
    if project.source == "globus":
        base = f"{project.globus.path.rstrip('/')}/{folder}".rstrip("/")
        raw = _globus("ls", "-r", "--recursive-depth-limit", "20", "--format", "json", f"{project.globus.endpoint}:{base}")
        files = [r for r in json.loads(raw)["DATA"] if r["type"] == "file" and Path(r["name"]).suffix.lower() in IMAGE_EXTS]
        return pd.DataFrame({"source_path": [f"{base}/{r['name']}" for r in files], "bytes": [r["size"] for r in files]})
    raise ValueError(f"unknown source {project.source!r}")


def choose(project, frames: pd.DataFrame, n: int | None = None, seed: int = 0) -> pd.DataFrame:
    """The batch: all of `frames`, or n of them at random. Frames the ledger already knows are never chosen again."""
    frames = frames[~frames.source_path.isin(load_ledger(project).source_path)]
    return frames if n is None or n >= len(frames) else frames.sample(n=n, random_state=seed).sort_values("source_path")


def stage(project, frames: pd.DataFrame, batch: str) -> Path:
    """A flat local folder holding the batch, ready to pass as image_dir.

    Disk: a batch that is exactly one existing flat folder is returned as it is; anything else is symlinked
    into <root>/batches/<batch>. Globus: the frames are transferred into <root>/batches/<batch>, sizes are
    checked, and the ledger records them as transferred."""
    names = frames.source_path.map(lambda p: Path(p).name)
    assert names.is_unique, f"batch {batch}: frame names repeat across folders, e.g. {names[names.duplicated()].iloc[0]}"
    if project.source == "disk":
        folders = frames.source_path.map(lambda p: str(Path(p).parent)).unique()
        if len(folders) == 1 and len(frames) == sum(1 for p in Path(folders[0]).iterdir() if p.suffix.lower() in IMAGE_EXTS):
            return Path(folders[0])
    out = Path(project.root) / "batches" / batch
    out.mkdir(parents=True, exist_ok=False)
    local = [str(out / name) for name in names]
    if project.source == "disk":
        for src, dst in zip(frames.source_path, local):
            os.symlink(src, dst)
        return out

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.writelines(f'"{src}" "{dst}"\n' for src, dst in zip(frames.source_path, local))
    task = json.loads(_globus("transfer", project.globus.endpoint, HIPERGATOR, "--batch", f.name, "--label",
                              f"{project.name} {batch}", "--preserve-timestamp", "--format", "json"))["task_id"]
    print(f"globus task {task}: {len(frames)} frames -> {out}", flush=True)
    subprocess.run(["globus", "task", "wait", task, "--polling-interval", "60"], check=True)
    bad = [p for p, b in zip(local, frames.bytes) if not Path(p).exists() or Path(p).stat().st_size != b]
    assert not bad, f"{len(bad)} frames missing or the wrong size after globus task {task}, e.g. {bad[:3]}"
    rows = pd.DataFrame({"source_path": frames.source_path.values, "local_path": local, "bytes": frames.bytes.values,
                         "status": "transferred", "batch": batch, "updated": _now()})
    save_ledger(project, pd.concat([load_ledger(project), rows], ignore_index=True))
    return out


def retain(project, image_dir: str, gate: float, annotated: set[str], audit_frac: float) -> pd.DataFrame | None:
    """After prediction, delete the frames of image_dir with no box >= gate when the project's retention is
    delete_empties. Annotated frames and a random audit_frac of the empties are kept. The manifest is written to
    <root>/deletions/ before any file is removed.

    Refuses, deleting nothing, when the prediction cache does not cover every frame of the folder, when it holds no
    box >= gate at all (a broken model would delete everything), or when more than MAX_DELETE_FRAC would go."""
    if project.retention == "keep":
        return None
    assert project.retention == "delete_empties", f"unknown retention {project.retention!r}"
    cache = Path(image_dir) / ".prediction_cache"
    predicted = set((cache / "predicted_frames.txt").read_text().split("\n")) - {""}
    frames = sorted(str(p) for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    missing = {f for f in set(frames) - predicted if Path(f).name not in annotated}
    assert not missing, f"{len(missing)} frames of {image_dir} were not predicted (pool_limit?); refusing to delete"

    boxes = pd.read_csv(cache / "pool_predictions.csv")
    assert (boxes.score >= gate).any(), f"{image_dir}: no box >= {gate} in the cache; refusing to delete"
    by_name = boxes.assign(name=boxes.image_path.map(lambda f: Path(f).name)).groupby("name").score.max()
    best = pd.Series(by_name.reindex([Path(f).name for f in frames]).fillna(0).values, index=frames)
    is_annotated = best.index.map(lambda f: Path(f).name in annotated)
    empty = pd.Series(best[(best < gate) & ~is_annotated].index)
    audit = set(empty.sample(frac=audit_frac, random_state=0)) if len(empty) else set()
    doomed = sorted(set(empty) - audit)
    assert len(doomed) <= MAX_DELETE_FRAC * len(best), f"{image_dir}: would delete {len(doomed)}/{len(best)}; refusing"

    decision = pd.Series("kept", index=best.index)
    decision[list(audit)] = "audit_kept"
    decision[doomed] = "deleted"
    manifest = pd.DataFrame({"frame": best.index, "max_score": best.values, "decision": decision.values,
                             "detector": (cache / "detection_checkpoint.txt").read_text().strip(), "gate": gate})
    out = Path(project.root) / "deletions" / f"{Path(image_dir).name}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)

    for f in map(Path, doomed):
        f.resolve().unlink()  # a symlinked disk batch deletes the frame itself, not only the link
        if f.is_symlink():
            f.unlink()
    if project.source == "globus":
        ledger = load_ledger(project)
        status = ledger.local_path.map(dict(zip(manifest.frame, manifest.decision)))
        hit = status.notna()
        ledger.loc[hit, "status"] = status[hit]
        ledger.loc[hit, "updated"] = _now()
        save_ledger(project, ledger)
    print(f"retain: deleted {len(doomed)} of {len(best)} frames, kept {(decision == 'kept').sum()}, "
          f"audit {len(audit)}; manifest {out}")
    return manifest
