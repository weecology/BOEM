"""Compare detection count and box size between two Arctic detection sets on the same frames.

Baseline is the zero-shot cache (production e2bc547c, <flight>/.prediction_cache/pool_predictions.csv) unless
--baseline gives a scripts/arctic_detect.py CSV. Candidate is an arctic_detect.py CSV (e.g. arm D). Only frames
in the candidate file are compared. Size is sqrt(box area) in source pixels.

    uv run python scripts/arctic_compare_detections.py PRED.csv [PRED2.csv ...] [--name "arm D"] [--baseline E2.csv] [--out DIR]

All PRED files are pooled as one candidate model (e.g. one file per flight).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
GATES = (0.30, 0.65)
SIZE_BANDS = [0, 16, 32, 64, 128, np.inf]


def camera(flight: str) -> str:
    if "_KAMERA_" not in flight:
        return "Nikon"
    return "KAMERA C" if flight.endswith("_C") else "KAMERA L+R"


def read_detect(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["flight"] = df.frame.map(lambda f: Path(f).parent.name)
    return df


def zero_shot(frames: pd.DataFrame) -> pd.DataFrame:
    """Zero-shot cache rows for the given frames, with an empty row for frames the cache has no box on."""
    parts = []
    for flight, group in frames.groupby("flight"):
        cache = pd.read_csv(ARCTIC / "imagery" / flight / ".prediction_cache" / "pool_predictions.csv")
        cache = cache[cache.image_path.isin(group.image_path)]
        parts.append(group[["frame", "image_path", "flight"]].merge(
            cache[["image_path", "xmin", "ymin", "xmax", "ymax", "score"]], on="image_path", how="left"))
    return pd.concat(parts, ignore_index=True)


def summarise(df: pd.DataFrame, model: str) -> pd.DataFrame:
    df = df.assign(camera=df.flight.map(camera), size=np.sqrt((df.xmax - df.xmin) * (df.ymax - df.ymin)))
    n_frames = df.groupby("camera").frame.nunique()
    rows = []
    for gate in GATES:
        boxes = df[df.score >= gate]
        for cam, group in list(boxes.groupby("camera")) + [("All", boxes)]:
            frames = n_frames.sum() if cam == "All" else n_frames[cam]
            bands = pd.cut(group["size"], SIZE_BANDS, right=False).value_counts(normalize=True).sort_index()
            rows.append({
                "model": model, "gate": gate, "camera": cam, "frames": frames,
                "boxes": len(group), "boxes_per_frame": round(len(group) / frames, 2),
                "frames_with_box": group.frame.nunique(),
                "pct_frames_with_box": round(100 * group.frame.nunique() / frames, 1),
                "size_p25": round(group["size"].quantile(0.25), 1), "size_median": round(group["size"].median(), 1),
                "size_p75": round(group["size"].quantile(0.75), 1),
                **{f"pct_size_{int(b.left)}-{b.right:g}": round(100 * v, 1) for b, v in bands.items()},
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--name", default="arm D")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    candidate = pd.concat([read_detect(p) for p in args.candidates], ignore_index=True)
    frames = candidate[["frame", "image_path", "flight"]].drop_duplicates("frame")
    baseline = read_detect(args.baseline) if args.baseline else zero_shot(frames)
    baseline = baseline[baseline.frame.isin(frames.frame)]
    table = pd.concat([summarise(baseline, "zero-shot e2bc547c"), summarise(candidate, args.name)])
    table = table.sort_values(["gate", "camera", "model"])
    if args.out:
        table.to_csv(args.out / "comparison.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
