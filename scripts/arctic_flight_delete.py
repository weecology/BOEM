"""Phase 5 delete, one KAMERA flight: screen it at the gate, back the manifest up to git, then delete the frames below it.

Reads the flight's scripts/arctic_detect.py pass. arctic_empty_screen.frames() asserts the pass covers every frame and
marks every frame an experiment uses as exempt (test sample, arm selections, arm D, arm E); exempt frames are never deleted.
Order: manifest -> git commit + push (annotations_backup_arctic/deletions/) -> delete. A failed push deletes nothing.
Deletes the RGB original and its imagery/ symlink; the meta.json beside it stays.

Refuses (deletes nothing) if: the flight is Nikon; the pass has no box at all (a broken model would delete everything);
more than MAX_FRAC of the flight would go; or an original is outside the NOAA delivery or not an _rgb.jpg.

    uv run python scripts/arctic_flight_delete.py DET_CSV --gate 0.65            # dry run: manifest only, no commit
    uv run python scripts/arctic_flight_delete.py DET_CSV --gate 0.65 --delete   # Ben 2026-12-24: new KAMERA + test fl102
"""
import argparse
import fcntl
import subprocess
from pathlib import Path

import pandas as pd

from scripts.arctic_empty_screen import ARCTIC, frames

DELIVERY = Path("/blue/ewhite/b.weinstein/BOEM/NOAA/2025_bowhead")
REPO = Path(__file__).resolve().parents[1]
BACKUP = REPO / "annotations_backup_arctic" / "deletions"
MAX_FRAC = 0.99


def git(*args: str) -> None:
    subprocess.run(["git", "-C", str(REPO), *args], check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("det_csv", type=Path)
    p.add_argument("--gate", type=float, required=True)
    p.add_argument("--delete", action="store_true")
    args = p.parse_args()
    flight = args.det_csv.stem
    assert "KAMERA" in flight, f"{flight}: only KAMERA flights are deleted"
    assert pd.read_csv(args.det_csv, usecols=["score"]).score.notna().any(), f"{flight}: no box at all, refusing"

    df = frames([args.det_csv])
    m = df[(df.max_score < args.gate) & df.exempt.isna()]
    frac = len(m) / len(df)
    print(f"{flight}: {len(df):,} frames, {df.exempt.notna().sum():,} exempt, {len(m):,} below {args.gate} "
          f"({100 * frac:.1f}%, {m.bytes.sum() / 1e9:.1f} GB)", flush=True)
    assert frac <= MAX_FRAC, f"{flight}: {100 * frac:.1f}% > {100 * MAX_FRAC:.0f}% would be deleted, refusing"
    assert all(Path(o).is_relative_to(DELIVERY) and o.endswith("_rgb.jpg") for o in m.original), "unexpected original path"

    out = BACKUP / f"{flight}_gate{args.gate}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    m[["flight", "frame", "original", "max_score", "bytes"]].to_csv(out, index=False)
    if not args.delete:
        print(f"dry run -> {out}")
        return
    with open(ARCTIC / ".delete_git.lock", "w") as lock:  # parallel per-flight jobs share one worktree
        fcntl.flock(lock, fcntl.LOCK_EX)
        git("add", str(out))
        git("commit", "-m", f"Arctic deletion manifest {flight} @ {args.gate}: {len(m)} frames", "--", str(out))
        git("push", "origin", "arctic-bowhead")
    for frame, original in zip(m.frame, m.original):
        Path(original).unlink()
        Path(frame).unlink()
    print(f"{flight}: deleted {len(m):,} frames, {m.bytes.sum() / 1e12:.3f} TB; manifest {out}")


if __name__ == "__main__":
    main()
