"""Batched survey ingest: pull imagery from Globus in chunks, annotate, retrain, screen, delete, repeat.

A survey (boem_conf/surveys/<survey>.yaml) is too big to hold on /blue at once. It is processed a chunk at a time,
and every remote file gets one row in a ledger, so a deleted frame is never pulled again.

    <ingest_root>/<survey>/ledger.csv   one row per remote file: new -> transferred -> kept | deleted | audit_kept
    <ingest_root>/<survey>/chunks.csv   one row per chunk: its stage, its SLURM jobs, its detector
    <ingest_root>/<survey>/chunks/<id>.csv, <id>_detect/, <id>_upload.csv   per-chunk files

Stages of a chunk (annotate waits on people, for days):
    transfer  Globus batch transfer of the chunk's files, sizes checked                  (CPU job)
    detect    the chunk's detector over every frame, boxes down to 0.30                  (GPU job per folder)
    upload    top n_annotate frames by max score -> the survey's Label Studio project     (GPU job: classifier pre-fill)
    annotate  wait until every uploaded frame is annotated; then pull: CSV + raw JSON -> git (pushed) -> delete tasks
    train     fine-tune detector + classifier on all of the survey's annotations          (GPU job, scripts/ingest_train.py)
    rescreen  the new detector over every frame of the chunk                             (GPU job per folder)
    done      after delete: frames with no box >= gate go, except annotated and an audit sample; manifest -> git first
The next chunk starts from the models the previous chunk trained.

`next` is the only command needed day to day. It advances the oldest unfinished chunk stage after stage (submitting
SLURM jobs) until it must wait, and says what it is waiting on. It is safe to run any time, from cron or by hand.

    uv run python scripts/ingest.py --survey neaq next
    uv run python scripts/ingest.py --survey neaq status
One-time setup of a survey:
    uv run python scripts/ingest.py --survey neaq list                       # globus ls -r -> ledger
    uv run python scripts/ingest.py --survey neaq adopt --kept --deleted M   # frames already on disk / deleted
"""
import argparse
import fcntl
import glob
import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
INGEST_ROOT = Path("/blue/ewhite/b.weinstein/BOEM/ingest")
ANNOTATIONS = Path("/blue/ewhite/b.weinstein/BOEM/annotations")
HIPERGATOR = "5dbaf795-8a7e-4dca-91aa-6e10d610c2b3"  # UFRC HiPerGator mapped collection (needs data_access consent)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
LEDGER_COLS = ["remote_path", "bytes", "remote_modified", "status", "chunk", "updated"]
CHUNK_COLS = ["chunk", "stage", "jobs", "folders", "files", "GB", "n_uploaded", "detector", "classifier",
              "detector_out", "classifier_out", "updated", "note"]
STAGES = ["transfer", "detect", "upload", "annotate", "train", "rescreen", "done"]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def survey_dir(cfg) -> Path:
    return INGEST_ROOT / cfg.survey


# ---------------------------------------------------------------- ledger

def load_ledger(cfg) -> pd.DataFrame:
    path = survey_dir(cfg) / "ledger.csv"
    return pd.read_csv(path, dtype={"chunk": "string"}) if path.exists() else pd.DataFrame(columns=LEDGER_COLS)


def save_ledger(cfg, ledger: pd.DataFrame) -> None:
    path = survey_dir(cfg) / "ledger.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger[LEDGER_COLS].sort_values("remote_path").to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)


def local_path(cfg, remote_path: str) -> Path:
    return Path(cfg.local_root) / remote_path.removeprefix(cfg.src_path.rstrip("/") + "/")


def globus(*args: str) -> str:
    return subprocess.run(["globus", *args], check=True, capture_output=True, text=True).stdout


def cmd_list(cfg, a):
    """Recursive listing of the source; new remote files enter the ledger. Raw listing kept for provenance."""
    raw = globus("ls", "-r", "--recursive-depth-limit", "20", "--format", "json", f"{cfg.src}:{cfg.src_path}")
    out = survey_dir(cfg) / f"remote_listing_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(raw)
    files = pd.DataFrame([r for r in json.loads(raw)["DATA"] if r["type"] == "file"])
    remote = pd.DataFrame({
        "remote_path": cfg.src_path.rstrip("/") + "/" + files["name"],
        "bytes": files["size"],
        "remote_modified": files["last_modified"],
    })
    remote["status"] = ["new" if Path(p).suffix.lower() in IMAGE_EXTS else "ignored" for p in remote.remote_path]
    remote["chunk"], remote["updated"] = pd.NA, now()

    ledger = load_ledger(cfg)
    known = ledger.merge(remote[["remote_path", "bytes"]], on="remote_path", suffixes=("", "_remote"))
    changed = known[known.bytes != known.bytes_remote]
    if len(changed):
        changed.to_csv(out.with_suffix(".conflicts.csv"), index=False)
        print(f"WARNING {len(changed)} known files changed size on the remote: {out.with_suffix('.conflicts.csv')}")
    added = remote[~remote.remote_path.isin(ledger.remote_path)]
    save_ledger(cfg, pd.concat([ledger, added], ignore_index=True))
    print(f"{len(remote)} remote files, {len(added)} new to the ledger. Listing: {out}")


def cmd_adopt(cfg, a):
    """Record frames that are already on disk (kept) or were deleted before the ledger existed."""
    ledger = load_ledger(cfg)
    local = ledger.remote_path.map(lambda p: str(local_path(cfg, p)))
    if a.kept:
        root = Path(cfg.local_root)
        on_disk = {str(p) for p in root.rglob("*") if p.is_file()}
        hit = local.isin(on_disk) & (ledger.status != "ignored")
        ledger.loc[hit, ["status", "updated"]] = "kept", now()
        print(f"kept: {hit.sum()}")
    for manifest in a.deleted or []:
        gone = {line.strip() for line in open(manifest) if line.strip()}
        hit = local.isin(gone)
        ledger.loc[hit, ["status", "updated"]] = "deleted", now()
        print(f"deleted ({manifest}): {hit.sum()} of {len(gone)} listed")
    save_ledger(cfg, ledger)


# ---------------------------------------------------------------- chunks

def load_chunks(cfg) -> pd.DataFrame:
    path = survey_dir(cfg) / "chunks.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=CHUNK_COLS)


def save_chunk(cfg, row: dict) -> None:
    chunks = load_chunks(cfg)
    chunks = pd.concat([chunks[chunks.chunk != row["chunk"]], pd.DataFrame([row])], ignore_index=True)
    chunks.reindex(columns=CHUNK_COLS).fillna("").sort_values("chunk").to_csv(survey_dir(cfg) / "chunks.csv", index=False)


def chunk_frames(cfg, chunk_id: str) -> pd.DataFrame:
    return pd.read_csv(survey_dir(cfg) / "chunks" / f"{chunk_id}.csv")


def plan_chunk(cfg, chunks: pd.DataFrame) -> dict | None:
    """Next chunk = whole leaf folders of `new` files, in path order, until the byte budget is reached. It starts
    from the models the last finished chunk trained, or the survey config's for the first chunk."""
    done = chunks[chunks.stage == "done"].sort_values("chunk")
    ledger = load_ledger(cfg)
    new = ledger[ledger.status == "new"].copy()
    if new.empty:
        return None
    new["folder"] = new.remote_path.map(lambda p: str(Path(p).parent))
    sizes = new.groupby("folder", sort=True).bytes.sum()
    picked = sizes[sizes.cumsum() <= cfg.budget_gb * 1e9].index.tolist() or [sizes.index[0]]
    chunk_id = f"{datetime.now():%Y%m%d_%H%M%S}"
    frames = new[new.folder.isin(picked)].drop(columns="folder")
    frames["local_path"] = frames.remote_path.map(lambda p: str(local_path(cfg, p)))
    out = survey_dir(cfg) / "chunks" / f"{chunk_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames.to_csv(out, index=False)
    return {"chunk": chunk_id, "stage": "transfer", "folders": str(len(picked)), "files": str(len(frames)),
            "GB": f"{frames.bytes.sum() / 1e9:.1f}", "updated": now(),
            "detector": done.detector_out.iloc[-1] if len(done) else cfg.detector,
            "classifier": done.classifier_out.iloc[-1] if len(done) else cfg.classifier}


def sbatch(script: str, *args: str) -> str:
    cmd = ["sbatch", "--parsable", str(REPO / "slurm" / script), *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=REPO).stdout.strip().split(";")[0]


def job_states(jobs: str) -> set[str]:
    out = subprocess.run(["sacct", "-n", "-X", "-P", "-o", "State", "-j", jobs], check=True, capture_output=True, text=True).stdout
    return {s.split()[0] for s in out.split()} or {"PENDING"}


def chunk_file(cfg, cid: str, suffix: str) -> Path:
    return survey_dir(cfg) / "chunks" / f"{cid}{suffix}"


def submit(cfg, row: dict, stage: str) -> str:
    """Submit the SLURM job(s) of a job stage; returns comma-separated job ids."""
    cid = row["chunk"]
    if stage == "transfer":
        return sbatch("ingest_cpu.sh", cfg.survey, "transfer", "--chunk", cid)
    if stage in {"detect", "rescreen"}:
        ckpt = row["detector"] if stage == "detect" else row["detector_out"]
        folders = sorted({str(Path(p).parent) for p in chunk_frames(cfg, cid).local_path})
        return ",".join(sbatch("ingest_detect.sh", "--ckpt", ckpt, "--frames", str(chunk_file(cfg, cid, ".csv")),
                               "--folder", f, "--out", str(chunk_file(cfg, cid, f"_{stage}"))) for f in folders)
    if stage == "upload":
        return sbatch("ingest_gpu.sh", "scripts/ingest.py", "--survey", cfg.survey, "upload", "--chunk", cid)
    if stage == "train":
        return sbatch("ingest_gpu.sh", "scripts/ingest_train.py", "--survey", cfg.survey, "--chunk", cid,
                      "--detector", row["detector"], "--classifier", row["classifier"])
    raise ValueError(f"{stage} has no job")


JOB_STAGES = {"transfer", "detect", "upload", "train", "rescreen"}


def cmd_next(cfg, a):
    """Advance chunks stage after stage until something must be waited on (a running job, annotators). Holds a lock,
    so the daily scrontab run and a manual run never advance the same chunk twice."""
    lock = open(survey_dir(cfg) / ".next.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    while advance(cfg):
        pass


def advance(cfg) -> bool:
    """One stage of the oldest unfinished chunk; False when it is waiting (or the survey is complete)."""
    chunks = load_chunks(cfg)
    open_ = chunks[chunks.stage != "done"]
    if open_.empty:
        row = plan_chunk(cfg, chunks)
        if row is None:
            print(f"{cfg.survey}: nothing new to pull; survey complete")
            return False
        row["jobs"] = submit(cfg, row, "transfer")
        save_chunk(cfg, row)
        print(f"chunk {row['chunk']}: {row['folders']} folders, {row['files']} files, {row['GB']} GB -> transfer job {row['jobs']}")
        return True

    row = open_.iloc[0].to_dict()
    cid, stage = row["chunk"], row["stage"]
    if stage in JOB_STAGES:
        states = job_states(row["jobs"])
        if states - {"COMPLETED"}:
            print(f"chunk {cid} {stage}: jobs {row['jobs']} {sorted(states)}")
            if states & {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}:
                print("  a job failed: fix it, then resubmit the stage with `rerun`")
            return False

    if stage == "annotate":
        done, total = annotation_progress(cfg, cid)
        print(f"chunk {cid} annotate: {done}/{total} frames annotated in Label Studio project '{cfg.ls_project}'")
        if done < total:
            return False
        pull(cfg, cid)
        following = "train"
    elif stage == "upload":
        row["n_uploaded"] = str(len(pd.read_csv(chunk_file(cfg, cid, "_upload.csv"))))
        following = "annotate"
    elif stage == "train":
        out = survey_dir(cfg) / "models" / cid
        assert (out / "detector.ckpt").exists() and (out / "classifier.ckpt").exists(), f"train job left no models in {out}"
        row.update(detector_out=str(out / "detector.ckpt"), classifier_out=str(out / "classifier.ckpt"))
        following = "rescreen"
    elif stage == "rescreen":
        delete(cfg, row)
        following = "done"
    else:
        following = STAGES[STAGES.index(stage) + 1]
    row.update(stage=following, jobs=submit(cfg, row, following) if following in JOB_STAGES else "", updated=now())
    save_chunk(cfg, row)
    print(f"chunk {cid}: {stage} complete -> {following} {row['jobs']}")
    return True


def cmd_rerun(cfg, a):
    """Resubmit the open chunk's current stage after a failed job."""
    chunks = load_chunks(cfg)
    row = chunks[chunks.stage != "done"].iloc[0].to_dict()
    assert row["stage"] in JOB_STAGES, f"{row['stage']} has no job to rerun"
    row.update(jobs=submit(cfg, row, row["stage"]), updated=now())
    save_chunk(cfg, row)
    print(f"chunk {row['chunk']} {row['stage']}: resubmitted {row['jobs']}")


# ---------------------------------------------------------------- stage work

def cmd_transfer(cfg, a):
    """Submit the chunk as one Globus batch transfer, wait, verify sizes on disk, mark `transferred`."""
    frames = chunk_frames(cfg, a.chunk)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.writelines(f'"{src}" "{dst}"\n' for src, dst in zip(frames.remote_path, frames.local_path))
    task = json.loads(globus("transfer", cfg.src, HIPERGATOR, "--batch", f.name, "--label", f"{cfg.survey} {a.chunk}",
                             "--preserve-timestamp", "--format", "json"))["task_id"]
    print(f"task {task}: {len(frames)} files; waiting", flush=True)
    subprocess.run(["globus", "task", "wait", task, "--polling-interval", "60"], check=True)

    bad = [p for p, b in zip(frames.local_path, frames.bytes) if not Path(p).exists() or Path(p).stat().st_size != b]
    if bad:
        raise SystemExit(f"{len(bad)} files missing or wrong size after task {task}, e.g. {bad[:3]}")
    ledger = load_ledger(cfg)
    hit = ledger.remote_path.isin(frames.remote_path)
    ledger.loc[hit, ["status", "chunk", "updated"]] = "transferred", a.chunk, now()
    save_ledger(cfg, ledger)
    print(f"chunk {a.chunk}: {hit.sum()} files transferred and verified")


def annotated_basenames() -> set[str]:
    """Every frame that already carries a human annotation anywhere in BOEM, so AL never sends it again."""
    names = set()
    for csv in glob.glob(str(ANNOTATIONS / "**" / "*.csv"), recursive=True):
        if "image_path" in pd.read_csv(csv, nrows=0).columns:
            names |= {Path(str(p)).name for p in pd.read_csv(csv, usecols=["image_path"]).image_path.dropna()}
    return names


def detections(cfg, cid: str, stage: str) -> pd.DataFrame:
    """One detect/rescreen pass over the chunk; asserts it covers every frame."""
    det = pd.concat([pd.read_csv(f) for f in glob.glob(str(chunk_file(cfg, cid, f"_{stage}") / "*.csv"))])
    missing = set(chunk_frames(cfg, cid).local_path) - set(det.frame)
    assert not missing, f"{stage} pass is missing {len(missing)} frames of chunk {cid}"
    return det


def classify(checkpoint: str, temperature: float | None, boxes: pd.DataFrame) -> pd.DataFrame:
    """Species label + score for each box with the chunk's classifier (same crops as the pipeline: DeepForest's
    crop-model wrapper)."""
    from deepforest import predict as df_predict
    from deepforest.model import CropModel
    from src import classification

    model = CropModel.load_from_checkpoint(checkpoint)
    classification.apply_temperature(model, temperature)
    model.create_trainer()
    out = []
    for folder, g in boxes.groupby(boxes.frame.map(lambda f: str(Path(f).parent))):
        g = g.reset_index(drop=True)
        g.root_dir = folder
        out.append(df_predict._crop_models_wrapper_(model, model.trainer, g))
    return pd.concat(out, ignore_index=True)


def cmd_upload(cfg, a):
    """Top n_annotate frames of the chunk by max detection score (>= gate), skipping frames with human labels, go to
    the survey's Label Studio project, pre-filled with the detector's boxes and the classifier's species."""
    from src import label_studio as ls
    from src.annotators import _sftp_client_kwargs

    chunks = load_chunks(cfg)
    row = chunks[chunks.chunk == a.chunk].iloc[0]
    boxes = detections(cfg, a.chunk, "detect")
    boxes = boxes[boxes.score >= cfg.gate]
    seen = annotated_basenames()
    best = boxes[~boxes.image_path.isin(seen)].groupby("frame").score.max().sort_values(ascending=False)
    chosen = best.head(cfg.n_annotate)
    print(f"chunk {a.chunk}: {len(best)} eligible frames, uploading {len(chosen)} (scores {chosen.min():.2f}-{chosen.max():.2f})", flush=True)

    temperature = cfg.classifier_temperature if row["classifier"] == cfg.classifier else None
    pre = classify(row["classifier"], temperature, boxes[boxes.frame.isin(chosen.index)])
    pre = pre.assign(label="Object", comet_id=Path(row["detector"]).parent.name)

    ls_cfg = OmegaConf.load(REPO / "boem_conf" / "annotation" / "label_studio.yaml").label_studio
    server = OmegaConf.load(REPO / "boem_conf" / "server" / "serenity.yaml")
    os.environ["LABEL_STUDIO_API_KEY"] = ls.get_api_key()
    sftp = ls.create_sftp_client(**_sftp_client_kwargs(server))
    for folder, group in pre.groupby(pre.frame.map(lambda f: str(Path(f).parent))):
        ls.upload_to_label_studio(
            images=sorted(group.frame.unique()), sftp_client=sftp, url=ls_cfg.url, project_name=cfg.ls_project,
            images_to_annotate_dir=folder, folder_name=ls_cfg.folder_name,
            preannotations={Path(f).name: g for f, g in group.groupby("frame")})
    # Written last: its existence means the upload finished.
    pd.DataFrame({"frame": chosen.index, "max_score": chosen.values}).to_csv(chunk_file(cfg, a.chunk, "_upload.csv"), index=False)
    print(f"chunk {a.chunk}: {len(chosen)} tasks in Label Studio project '{cfg.ls_project}'")


def ls_project(cfg):
    from src import label_studio as ls
    ls_cfg = OmegaConf.load(REPO / "boem_conf" / "annotation" / "label_studio.yaml").label_studio
    os.environ["LABEL_STUDIO_API_KEY"] = ls.get_api_key()
    return ls.connect_to_label_studio(url=ls_cfg.url, project_name=cfg.ls_project)


def uploaded_names(cfg, cid: str) -> set[str]:
    return {Path(f).name for f in pd.read_csv(chunk_file(cfg, cid, "_upload.csv")).frame}


def annotation_progress(cfg, cid: str) -> tuple[int, int]:
    """(annotated, uploaded) for the chunk: a frame counts once its task has an annotation, or once its task is
    gone from the server (pulled and deleted)."""
    uploaded = uploaded_names(cfg, cid)
    open_tasks = {Path(t["data"]["image"]).name for t in ls_project(cfg).get_tasks() if not t.get("annotations")}
    return len(uploaded - open_tasks), len(uploaded)


def git_backup(paths: list[Path], message: str) -> None:
    """Commit files under the repo and push the current branch; raises (so nothing is deleted) if the push fails."""
    git = ["git", "-C", str(REPO)]
    subprocess.run([*git, "add", *map(str, paths)], check=True)
    if subprocess.run([*git, "diff", "--cached", "--quiet"]).returncode:
        subprocess.run([*git, "commit", "-q", "-m", message], check=True)
    subprocess.run([*git, "push", "-q", "origin", "HEAD"], check=True)


def pull(cfg, cid: str) -> None:
    """Download the chunk's annotated tasks to CSV, back the CSVs and the raw task JSON up to git (pushed), and only
    then delete those tasks from Label Studio. Safe to repeat: a chunk whose tasks are gone was pulled already."""
    from src import label_studio as ls
    project = ls_project(cfg)
    uploaded = uploaded_names(cfg, cid)
    tasks = [t for t in ls.get_annotated_tasks(project) if Path(t["data"]["image"]).name in uploaded]
    csv_dir = ANNOTATIONS / cfg.survey / cid
    if not tasks:
        assert list(csv_dir.rglob("*.csv")), f"chunk {cid}: no annotated tasks on the server and no pulled CSVs"
        return
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    ls.download_completed_tasks(project, csv_dir=str(csv_dir), tasks=tasks)
    backup = REPO / "annotations_backup" / cfg.survey / cid
    backup.mkdir(parents=True, exist_ok=True)
    (backup / f"tasks_{stamp}.json").write_text(json.dumps(tasks, indent=1, default=str))  # raw: the CSV drops boxes with no species
    for csv in csv_dir.rglob("*.csv"):
        dst = backup / csv.relative_to(csv_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(csv.read_bytes())
    git_backup([backup], f"Back up {cfg.survey} chunk {cid} annotations ({len(tasks)} tasks)")
    for t in tasks:
        project.delete_task(t["id"])
    print(f"chunk {cid}: pulled {len(tasks)} tasks -> {csv_dir}, backed up to {backup}, deleted from Label Studio")


MAX_DELETE_FRAC = 0.99


def delete(cfg, row: dict) -> None:
    """Delete the chunk's frames with no box >= gate in the rescreen pass, except annotated frames and a random
    audit sample. Manifest -> git (pushed) -> unlink -> ledger. Refuses, deleting nothing, if the pass has no box at all
    (a broken model would delete everything) or more than MAX_DELETE_FRAC of the chunk would go."""
    cid = row["chunk"]
    det = detections(cfg, cid, "rescreen")
    assert (det.score >= cfg.gate).any(), f"chunk {cid}: rescreen has no box >= {cfg.gate}; refusing to delete"
    best = det.groupby("frame").score.max().reindex(chunk_frames(cfg, cid).local_path).fillna(0)
    annotated = uploaded_names(cfg, cid) | annotated_basenames()
    is_annotated = best.index.map(lambda f: Path(f).name in annotated)
    empty = best[(best < cfg.gate) & ~is_annotated].index
    audit = pd.Series(empty).sample(frac=cfg.audit_frac, random_state=int(cid.replace("_", "")) % 2**32)
    doomed = sorted(set(empty) - set(audit))
    assert len(doomed) <= MAX_DELETE_FRAC * len(best), f"chunk {cid}: would delete {len(doomed)}/{len(best)}; refusing"

    decision = pd.Series("kept", index=best.index)
    decision[list(audit)] = "audit_kept"
    decision[doomed] = "deleted"
    manifest = pd.DataFrame({"frame": best.index, "max_score": best.values, "decision": decision.values,
                             "detector": row["detector_out"], "gate": cfg.gate})
    backup = REPO / "annotations_backup" / cfg.survey / "deletions" / f"{cid}.csv"
    backup.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(backup, index=False)
    manifest.to_csv(chunk_file(cfg, cid, "_deletions.csv"), index=False)
    git_backup([backup], f"{cfg.survey} chunk {cid}: delete manifest ({len(doomed)} of {len(best)} frames)")

    freed = sum(Path(f).stat().st_size for f in doomed)
    for f in doomed:
        Path(f).unlink()
    ledger = load_ledger(cfg)
    by_local = dict(zip(manifest.frame, manifest.decision))
    status = ledger.remote_path.map(lambda p: by_local.get(str(local_path(cfg, p))))
    ledger.loc[status.notna(), "status"] = status[status.notna()]
    ledger.loc[status.notna(), "updated"] = now()
    save_ledger(cfg, ledger)
    print(f"chunk {cid}: deleted {len(doomed)} of {len(best)} frames ({freed / 1e9:.1f} GB); "
          f"kept {(decision == 'kept').sum()}, audit {len(audit)}; manifest {backup}")


def cmd_status(cfg, a):
    ledger = load_ledger(cfg)
    print(ledger.groupby("status").bytes.agg(files="count", TB=lambda b: round(b.sum() / 1e12, 3)).to_string())
    chunks = load_chunks(cfg)
    if len(chunks):
        print()
        print(chunks[["chunk", "stage", "jobs", "folders", "files", "GB", "n_uploaded", "updated"]].to_string(index=False))
        for r in chunks.itertuples():
            print(f"  {r.chunk}: detector {r.detector} -> {r.detector_out or '-'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--survey", required=True, help="boem_conf/surveys/<survey>.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["list", "next", "rerun", "status"]:
        sub.add_parser(name)
    ad = sub.add_parser("adopt")
    ad.add_argument("--kept", action="store_true", help="mark files found under local_root as kept")
    ad.add_argument("--deleted", nargs="*", help="manifests of absolute local paths that were deleted")
    for name in ["transfer", "upload"]:
        sub.add_parser(name).add_argument("--chunk", required=True)
    a = p.parse_args()
    cfg = OmegaConf.load(REPO / "boem_conf" / "surveys" / f"{a.survey}.yaml")
    {"list": cmd_list, "adopt": cmd_adopt, "next": cmd_next, "rerun": cmd_rerun, "status": cmd_status,
     "transfer": cmd_transfer, "upload": cmd_upload}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
