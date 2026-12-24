"""Batched Globus ingest: pull a survey in chunks that fit on /blue, never re-pulling what was screened and deleted.

Every remote file of a survey gets one row in a ledger (<ingest_root>/<survey>/ledger.csv). A chunk is an explicit
file list of rows the ledger has not yet received, so a folder sync never re-sends deleted frames.

    status: new -> transferred -> kept | deleted | audit_kept      (ignored: extensions we never pull)

Subcommands (run in order, one chunk at a time):
    list      globus ls -r the source; add unseen remote files to the ledger as `new`
    adopt     mark files already on disk as `kept`, and paths in deletion manifests as `deleted`
    plan      pick the next chunk: whole leaf folders of `new` files, up to a byte budget -> chunks/<id>.csv
    transfer  submit the chunk with `globus transfer --batch`, wait, check sizes, mark `transferred`
    status    per-status counts and bytes

Deletion is not done here: the screening step writes the list of frames it deleted, and `adopt --deleted` records it.
"""
import argparse
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

INGEST_ROOT = Path("/blue/ewhite/b.weinstein/BOEM/ingest")
HIPERGATOR = "5dbaf795-8a7e-4dca-91aa-6e10d610c2b3"  # UFRC HiPerGator mapped collection (needs data_access consent)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
COLUMNS = ["remote_path", "bytes", "remote_modified", "status", "chunk", "updated"]


def ledger_path(survey: str) -> Path:
    return INGEST_ROOT / survey / "ledger.csv"


def load_ledger(survey: str) -> pd.DataFrame:
    path = ledger_path(survey)
    return pd.read_csv(path, dtype={"chunk": "string"}) if path.exists() else pd.DataFrame(columns=COLUMNS)


def save_ledger(survey: str, ledger: pd.DataFrame) -> None:
    path = ledger_path(survey)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    ledger[COLUMNS].sort_values("remote_path").to_csv(tmp, index=False)
    tmp.replace(path)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def globus(*args: str) -> str:
    return subprocess.run(["globus", *args], check=True, capture_output=True, text=True).stdout


def cmd_list(a):
    """Recursive listing of the source; new remote files enter the ledger. Raw listing kept for provenance."""
    raw = globus("ls", "-r", "--recursive-depth-limit", "20", "--format", "json", f"{a.src}:{a.src_path}")
    out = INGEST_ROOT / a.survey / f"remote_listing_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(raw)
    files = pd.DataFrame([r for r in json.loads(raw)["DATA"] if r["type"] == "file"])
    remote = pd.DataFrame({
        "remote_path": a.src_path.rstrip("/") + "/" + files["name"],
        "bytes": files["size"],
        "remote_modified": files["last_modified"],
    })
    remote["status"] = ["new" if Path(p).suffix.lower() in IMAGE_EXTS else "ignored" for p in remote.remote_path]
    remote["chunk"], remote["updated"] = pd.NA, now()

    ledger = load_ledger(a.survey)
    known = ledger.merge(remote[["remote_path", "bytes"]], on="remote_path", suffixes=("", "_remote"))
    changed = known[known.bytes != known.bytes_remote]
    if len(changed):
        changed.to_csv(out.with_suffix(".conflicts.csv"), index=False)
        print(f"WARNING {len(changed)} known files changed size on the remote: {out.with_suffix('.conflicts.csv')}")
    added = remote[~remote.remote_path.isin(ledger.remote_path)]
    save_ledger(a.survey, pd.concat([ledger, added], ignore_index=True))
    print(f"{len(remote)} remote files, {len(added)} new to the ledger. Listing: {out}")


def cmd_adopt(a):
    """Record frames that are already on disk (kept) or were deleted before the ledger existed."""
    ledger = load_ledger(a.survey)
    rel = ledger.remote_path.str.removeprefix(a.src_path.rstrip("/") + "/")
    root = Path(a.local_root)
    if a.kept:
        on_disk = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        hit = rel.isin(on_disk) & (ledger.status != "ignored")
        ledger.loc[hit, ["status", "updated"]] = "kept", now()
        print(f"kept: {hit.sum()}")
    for manifest in a.deleted or []:
        gone = {str(Path(line.strip()).relative_to(root)) for line in open(manifest) if line.strip()}
        hit = rel.isin(gone)
        ledger.loc[hit, ["status", "updated"]] = "deleted", now()
        print(f"deleted ({manifest}): {hit.sum()} of {len(gone)} listed")
    save_ledger(a.survey, ledger)


def cmd_plan(a):
    """Next chunk = whole leaf folders of `new` files, in path order, until the byte budget is reached."""
    ledger = load_ledger(a.survey)
    new = ledger[ledger.status == "new"].copy()
    if new.empty:
        print("nothing new to pull")
        return
    new["folder"] = new.remote_path.map(lambda p: str(Path(p).parent))
    sizes = new.groupby("folder", sort=True).bytes.sum()
    budget = a.budget_gb * 1e9
    picked = sizes[sizes.cumsum() <= budget].index.tolist() or [sizes.index[0]]  # one folder even if over budget
    chunk_id = f"{datetime.now():%Y%m%d_%H%M%S}"
    chunk = new[new.folder.isin(picked)].drop(columns="folder")
    out = INGEST_ROOT / a.survey / "chunks" / f"{chunk_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    chunk.to_csv(out, index=False)
    print(f"chunk {chunk_id}: {len(picked)} folders, {len(chunk)} files, {chunk.bytes.sum() / 1e9:.1f} GB -> {out}")


def cmd_transfer(a):
    """Submit the chunk as one Globus batch transfer, wait, verify sizes on disk, mark `transferred`."""
    chunk = pd.read_csv(a.chunk)
    chunk_id = Path(a.chunk).stem
    dest_root = Path(a.local_root)
    src_prefix = a.src_path.rstrip("/") + "/"
    dests = [dest_root / p.removeprefix(src_prefix) for p in chunk.remote_path]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.writelines(f'"{src}" "{dst}"\n' for src, dst in zip(chunk.remote_path, dests))
    task = json.loads(globus("transfer", a.src, a.dst, "--batch", f.name, "--label", f"{a.survey} {chunk_id}",
                             "--preserve-timestamp", "--format", "json"))["task_id"]
    print(f"task {task}: {len(chunk)} files; waiting")
    subprocess.run(["globus", "task", "wait", task, "--polling-interval", "60"], check=True)

    sizes = {str(p): p.stat().st_size for p in dests if p.exists()}
    ok = [sizes.get(str(d)) == b for d, b in zip(dests, chunk.bytes)]
    if not all(ok):
        raise SystemExit(f"{ok.count(False)} files missing or wrong size after task {task}")
    ledger = load_ledger(a.survey)
    hit = ledger.remote_path.isin(chunk.remote_path)
    ledger.loc[hit, ["status", "chunk", "updated"]] = "transferred", chunk_id, now()
    save_ledger(a.survey, ledger)
    print(f"chunk {chunk_id}: {hit.sum()} files transferred and verified")


def cmd_status(a):
    ledger = load_ledger(a.survey)
    print(ledger.groupby("status").bytes.agg(files="count", TB=lambda b: round(b.sum() / 1e12, 3)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--survey", required=True, help="ledger name, e.g. neaq")
    p.add_argument("--src", help="source collection id")
    p.add_argument("--src-path", default="/", help="survey root on the source collection")
    p.add_argument("--local-root", help="where the survey lives on /blue (mirrors src-path)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    ad = sub.add_parser("adopt")
    ad.add_argument("--kept", action="store_true", help="mark files found under --local-root as kept")
    ad.add_argument("--deleted", nargs="*", help="manifests of absolute paths that were deleted")
    sub.add_parser("plan").add_argument("--budget-gb", type=float, default=1000)
    tr = sub.add_parser("transfer")
    tr.add_argument("--chunk", required=True)
    tr.add_argument("--dst", default=HIPERGATOR)
    sub.add_parser("status")
    a = p.parse_args()
    {"list": cmd_list, "adopt": cmd_adopt, "plan": cmd_plan, "transfer": cmd_transfer, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
