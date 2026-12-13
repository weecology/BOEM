"""Per-flight and per-camera summary of the Arctic zero-shot prediction caches (production detector e2bc547c, floor 0.30).

Frames are the symlinked images in each flight dir; boxes come from <flight>/.prediction_cache/pool_predictions.csv.
Writes /blue/ewhite/b.weinstein/BOEM/arctic/zeroshot_summary.csv and prints markdown tables.

    uv run python scripts/arctic_zeroshot_summary.py
"""
from pathlib import Path

import pandas as pd

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
GATE = 0.65
TEST_FLIGHTS = set((ARCTIC / "test_flights.txt").read_text().split())


def camera(flight: str) -> str:
    if "_KAMERA_" not in flight:
        return "Nikon"
    return "KAMERA C" if flight.endswith("_C") else "KAMERA L+R"


def summarise(flight_dir: Path) -> dict:
    cache = pd.read_csv(flight_dir / ".prediction_cache" / "pool_predictions.csv")
    gated = cache[cache.score >= GATE]
    return {
        "flight": flight_dir.name,
        "camera": camera(flight_dir.name),
        "test": flight_dir.name in TEST_FLIGHTS,
        "frames": sum(1 for p in flight_dir.iterdir() if p.is_symlink()),
        "boxes_030": len(cache),
        "frames_030": cache.image_path.nunique(),
        "boxes_065": len(gated),
        "frames_065": gated.image_path.nunique(),
    }


def markdown(df: pd.DataFrame) -> str:
    rows = [df.columns.tolist(), ["---"] * len(df.columns)] + df.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def main() -> None:
    flights = sorted(d for d in (ARCTIC / "imagery").iterdir() if (d / ".prediction_cache" / "pool_predictions.csv").exists())
    df = pd.DataFrame([summarise(d) for d in flights])
    df.to_csv(ARCTIC / "zeroshot_summary.csv", index=False)
    cols = ["frames", "boxes_030", "frames_030", "boxes_065", "frames_065"]
    by_camera = df.groupby("camera")[cols].sum()
    by_camera.loc["Total"] = by_camera.sum()
    by_camera["pct_frames_065"] = (100 * by_camera.frames_065 / by_camera.frames).round(1)
    print(f"{len(df)} flights\n")
    print(markdown(by_camera.reset_index()))
    print()
    print(markdown(df))


if __name__ == "__main__":
    main()
