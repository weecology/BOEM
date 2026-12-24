"""Phase 5 screen: which Arctic frames would a detector gate call empty, and how much space would deleting them free.

Reads one detector's full-flight passes (scripts/arctic_detect.py --flight output, floor 0.30), one CSV per flight
under each DET_DIR. A frame is "flagged" (kept) if any box scores >= the gate. Every frame any experiment uses is
exempt whatever its score: the LS 226 test sample, every human-arm round selection, arm D (LLM) frames and arm E
(random empty) source frames. Deletable = not flagged and not exempt. Bytes are the RGB original behind each symlink
(the delivery has no IR .tif; the few-KB meta.json beside each KAMERA frame is not counted and stays).

    uv run python scripts/arctic_empty_screen.py DET_DIR [DET_DIR ...]                    # table per camera x gate
    uv run python scripts/arctic_empty_screen.py DET_DIR ... --manifest 0.65 --kamera-only --out CSV  # deletion manifest at one gate

Nikon frames stay out of any deletion for now (Ben 2026-12-24): the screen finds no box on the LS 226 Nikon bird flock.

Deletes nothing. The manifest (frame, original path, max score, bytes) is what a later, separate delete step reads.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
E = ARCTIC / "experiments"
GATES = (0.30, 0.40, 0.50, 0.65)


def exempt() -> pd.Series:
    """Basename -> reason, for every frame an experiment uses."""
    sources = {"test_sample": [ARCTIC / "annotations" / "test_sample.csv"],
               "human_arms": sorted((E / "arms").glob("round_*/selection.csv")),
               "arm_D_llm": sorted((E / "llm_arm").glob("round_*/labels.csv"))}
    out = {}
    for reason, files in sources.items():
        for f in files:
            out.update({os.path.basename(p): reason for p in pd.read_csv(f).image_path})
    for f in (E / "empty_arm" / "round_0").glob("*.csv"):
        out.update({os.path.basename(p): "arm_E_empty" for p in pd.read_csv(f).source_image})
    return pd.Series(out, name="exempt")


def camera(flight: str) -> str:
    if "NIKON" in flight:
        return "Nikon"
    return "KAMERA center" if flight.endswith("_C") else "KAMERA oblique"


def frames(det_dirs: list[Path]) -> pd.DataFrame:
    """One row per frame: flight, max score (0 if no box), original path, bytes, exempt reason."""
    det = pd.concat([pd.read_csv(f, usecols=["frame", "score"]).assign(flight=f.stem)
                     for d in det_dirs for f in sorted(d.glob("*.csv"))], ignore_index=True)
    df = det.groupby(["flight", "frame"]).score.max().fillna(0.0).rename("max_score").reset_index()
    for flight, g in df.groupby("flight"):  # a partial flight pass would silently shrink the screen
        n = sum(1 for p in (ARCTIC / "imagery" / flight).iterdir() if p.is_symlink())
        assert len(g) == n, f"{flight}: {len(g)} of {n} frames screened"
    df["camera"] = df.flight.map(camera)
    df["original"] = [os.path.realpath(f) for f in df.frame]
    with ThreadPoolExecutor(32) as pool:
        df["bytes"] = list(pool.map(lambda p: os.stat(p).st_size, df.original))
    return df.join(exempt(), on=df.frame.map(os.path.basename))


def table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gate in GATES:
        df["delete"] = (df.max_score < gate) & df.exempt.isna()
        for cam, g in [*df.groupby("camera"), ("all", df)]:
            rows.append(dict(gate=gate, camera=cam, frames=len(g), flagged=int((g.max_score >= gate).sum()),
                             exempt=int(g.exempt.notna().sum()), deletable=int(g.delete.sum()),
                             deletable_pct=round(100 * g.delete.mean(), 1), deletable_TB=round(g.bytes[g.delete].sum() / 1e12, 2),
                             kept_TB=round(g.bytes[~g.delete].sum() / 1e12, 2)))
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("det_dirs", type=Path, nargs="+")
    p.add_argument("--manifest", type=float, help="gate for the deletion manifest")
    p.add_argument("--out", type=Path)
    p.add_argument("--kamera-only", action="store_true", help="leave every Nikon frame out of the manifest")
    args = p.parse_args()
    df = frames(args.det_dirs)
    print(df.groupby("exempt").size().to_string(), "\n")
    print(table(df).to_string(index=False))
    if args.manifest is not None:
        m = df[(df.max_score < args.manifest) & df.exempt.isna()]
        if args.kamera_only:
            m = m[m.camera != "Nikon"]
        m[["flight", "frame", "original", "max_score", "bytes"]].to_csv(args.out, index=False)
        print(f"\n{len(m):,} frames, {m.bytes.sum() / 1e12:.2f} TB below {args.manifest} -> {args.out}")


if __name__ == "__main__":
    main()
