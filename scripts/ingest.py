"""Batched survey ingest: pull imagery from Globus in chunks, annotate, retrain, screen, delete, repeat.

A survey (boem_conf/surveys/<survey>.yaml) is too big to hold on /blue at once. It is processed a chunk at a time,
and every remote file gets one row in a ledger, so a deleted frame is never pulled again.

    <ingest_root>/<survey>/ledger.csv   one row per remote file: new -> transferred -> kept | deleted | audit_kept
    <ingest_root>/<survey>/chunks.csv   one row per chunk: its stage, its SLURM jobs, its detector
    <ingest_root>/<survey>/chunks/<id>.csv, <id>_detect/, <id>_upload.csv   per-chunk files

Stages of a chunk (the annotate stage waits on people, for days):
    transfer -> detect -> upload -> annotate -> pull -> train -> rescreen -> delete -> done

`next` is the only command needed day to day. It looks at the oldest unfinished chunk, and either advances it
(submitting the next SLURM job) or says what it is waiting on. It is safe to run any time, from cron or by hand.

    uv run python scripts/ingest.py --survey neaq next
    uv run python scripts/ingest.py --survey neaq status
One-time setup of a survey:
    uv run python scripts/ingest.py --survey neaq list                       # globus ls -r -> ledger
    uv run python scripts/ingest.py --survey neaq adopt --kept --deleted M   # frames already on disk / deleted
"""
import argparse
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
CHUNK_COLS = ["chunk", "stage", "jobs", "detector", "folders", "files", "GB", "n_uploaded", "updated", "note"]
STAGES = ["transfer", "detect", "upload", "annotate", "pull", "train", "rescreen", "delete", "done"]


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
    chunks[CHUNK_COLS].sort_values("chunk").to_csv(survey_dir(cfg) / "chunks.csv", index=False)


def chunk_frames(cfg, chunk_id: str) -> pd.DataFrame:
    return pd.read_csv(survey_dir(cfg) / "chunks" / f"{chunk_id}.csv")


def plan_chunk(cfg) -> dict | None:
    """Next chunk = whole leaf folders of `new` files, in path order, until the byte budget is reached."""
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
            "GB": f"{frames.bytes.sum() / 1e9:.1f}", "detector": cfg.detector, "updated": now()}


def sbatch(script: str, *args: str, after: str | None = None) -> str:
    cmd = ["sbatch", "--parsable", *(["--dependency", f"afterok:{after}"] if after else []), str(REPO / "slurm" / script), *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=REPO).stdout.strip().split(";")[0]


def job_states(jobs: str) -> set[str]:
    out = subprocess.run(["sacct", "-n", "-X", "-P", "-o", "State", "-j", jobs], check=True, capture_output=True, text=True).stdout
    return {s.split()[0] for s in out.split()} or {"PENDING"}


def cmd_next(cfg, a):
    """Advance the oldest unfinished chunk by one stage, or report what it is waiting on."""
    chunks = load_chunks(cfg)
    open_ = chunks[chunks.stage != "done"]
    if open_.empty:
        row = plan_chunk(cfg)
        if row is None:
            print(f"{cfg.survey}: nothing new to pull; survey complete")
            return
        row["jobs"] = sbatch("ingest_cpu.sh", cfg.survey, "transfer", "--chunk", row["chunk"])
        save_chunk(cfg, row)
        print(f"chunk {row['chunk']}: {row['folders']} folders, {row['files']} files, {row['GB']} GB -> transfer job {row['jobs']}")
        return

    row = open_.iloc[0].to_dict()
    cid, stage = row["chunk"], row["stage"]
    if stage in {"transfer", "detect", "upload"} and row.get("jobs"):
        states = job_states(row["jobs"])
        if states - {"COMPLETED"}:
            print(f"chunk {cid} {stage}: jobs {row['jobs']} {sorted(states)}")
            if states & {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}:
                print("  a job failed: fix it, then resubmit that stage with `rerun`")
            return

    if stage == "transfer":
        frames = chunk_frames(cfg, cid)
        folders = sorted({str(Path(p).parent) for p in frames.local_path})
        jobs = [sbatch("ingest_detect.sh", "--ckpt", row["detector"], "--frames", str(survey_dir(cfg) / "chunks" / f"{cid}.csv"),
                       "--folder", f, "--out", str(survey_dir(cfg) / "chunks" / f"{cid}_detect")) for f in folders]
        row.update(stage="detect", jobs=",".join(jobs))
    elif stage == "detect":
        row.update(stage="upload", jobs=sbatch("ingest_cpu.sh", cfg.survey, "upload", "--chunk", cid))
    elif stage == "upload":
        row.update(stage="annotate", jobs="", n_uploaded=str(len(pd.read_csv(survey_dir(cfg) / "chunks" / f"{cid}_upload.csv"))))
    elif stage == "annotate":
        done, total = annotation_progress(cfg, cid)
        print(f"chunk {cid} annotate: {done}/{total} frames annotated in Label Studio project '{cfg.ls_project}'")
        if done < total:
            return
        row.update(stage="pull", jobs="")
    else:
        print(f"chunk {cid} {stage}: this stage is not built yet")
        return
    row["updated"] = now()
    save_chunk(cfg, row)
    print(f"chunk {cid}: {stage} complete -> {row['stage']} {row['jobs']}")


def cmd_rerun(cfg, a):
    """Resubmit the open chunk's current stage after a failed job."""
    chunks = load_chunks(cfg)
    row = chunks[chunks.stage != "done"].iloc[0].to_dict()
    if row["stage"] == "transfer":
        row["jobs"] = sbatch("ingest_cpu.sh", cfg.survey, "transfer", "--chunk", row["chunk"])
        save_chunk(cfg, row)
        print(f"chunk {row['chunk']} transfer: resubmitted {row['jobs']}")
        return
    prev = {"detect": "transfer", "upload": "detect"}[row["stage"]]
    save_chunk(cfg, {**row, "stage": prev, "jobs": ""})  # no job to wait on, so `next` resubmits the stage
    cmd_next(cfg, a)


# ---------------------------------------------------------------- stage work (run inside SLURM jobs)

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
        cols = pd.read_csv(csv, nrows=0).columns
        if "image_path" in cols:
            names |= {Path(p).name for p in pd.read_csv(csv, usecols=["image_path"]).image_path.dropna()}
    return names


def cmd_upload(cfg, a):
    """Top n_annotate frames of the chunk by max detection score (>= gate) go to the survey's Label Studio project,
    pre-filled with the detector's boxes."""
    from src import label_studio as ls
    from src.annotators import _sftp_client_kwargs

    det = pd.concat([pd.read_csv(f) for f in glob.glob(str(survey_dir(cfg) / "chunks" / f"{a.chunk}_detect" / "*.csv"))])
    frames = chunk_frames(cfg, a.chunk)
    assert set(det.frame) == set(frames.local_path), "detection did not cover every frame of the chunk"
    boxes = det[det.score >= cfg.gate]
    seen = annotated_basenames()
    best = boxes[~boxes.image_path.isin(seen)].groupby("frame").score.max().sort_values(ascending=False)
    chosen = best.head(cfg.n_annotate)
    pd.DataFrame({"frame": chosen.index, "max_score": chosen.values}).to_csv(
        survey_dir(cfg) / "chunks" / f"{a.chunk}_upload.csv", index=False)
    print(f"chunk {a.chunk}: {len(best)} eligible frames, uploading {len(chosen)} (scores {chosen.min():.2f}-{chosen.max():.2f})")

    ls_cfg = OmegaConf.load(REPO / "boem_conf" / "annotation" / "label_studio.yaml").label_studio
    server = OmegaConf.load(REPO / "boem_conf" / "server" / "serenity.yaml")
    os.environ["LABEL_STUDIO_API_KEY"] = ls.get_api_key()
    sftp = ls.create_sftp_client(**_sftp_client_kwargs(server))
    detector_id = Path(cfg.detector).parent.name
    pre = boxes[boxes.frame.isin(chosen.index)].assign(label="Object", comet_id=detector_id)
    for folder, group in pre.groupby(pre.frame.map(lambda f: str(Path(f).parent))):
        images = sorted(group.frame.unique())
        ls.upload_to_label_studio(
            images=images, sftp_client=sftp, url=ls_cfg.url, project_name=cfg.ls_project,
            images_to_annotate_dir=folder, folder_name=ls_cfg.folder_name,
            preannotations={Path(f).name: g for f, g in group.groupby("frame")})
    print(f"chunk {a.chunk}: {len(chosen)} tasks in Label Studio project '{cfg.ls_project}'")


def annotation_progress(cfg, chunk_id: str) -> tuple[int, int]:
    """(annotated, uploaded) for the chunk's frames: a frame counts once its task has an annotation, or its task is
    gone from the server (pulled and deleted)."""
    from src import label_studio as ls
    ls_cfg = OmegaConf.load(REPO / "boem_conf" / "annotation" / "label_studio.yaml").label_studio
    os.environ["LABEL_STUDIO_API_KEY"] = ls.get_api_key()
    project = ls.connect_to_label_studio(url=ls_cfg.url, project_name=cfg.ls_project)
    uploaded = {Path(f).name for f in pd.read_csv(survey_dir(cfg) / "chunks" / f"{chunk_id}_upload.csv").frame}
    open_tasks = {Path(t["data"]["image"]).name for t in project.get_tasks() if not t.get("annotations")}
    return len(uploaded - open_tasks), len(uploaded)


def cmd_status(cfg, a):
    ledger = load_ledger(cfg)
    print(ledger.groupby("status").bytes.agg(files="count", TB=lambda b: round(b.sum() / 1e12, 3)).to_string())
    chunks = load_chunks(cfg)
    if len(chunks):
        print()
        print(chunks[["chunk", "stage", "jobs", "folders", "files", "GB", "n_uploaded", "updated"]].to_string(index=False))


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
