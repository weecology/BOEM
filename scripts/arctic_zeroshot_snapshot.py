"""Snapshot of the Arctic zero-shot pass for the status dashboard: every cached box, per-flight frame totals,
job states, and context crops of the highest-scoring boxes. Re-run any time; reads only finished caches.

    uv run python scripts/arctic_zeroshot_snapshot.py
"""
import subprocess
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
OUT = ARCTIC / "snapshot"
BENCH = ARCTIC / "benchmark" / "bench_20250803_KAMERA_fl103_C"
N_CROPS = 48


def camera(flight: str) -> str:
    if "_KAMERA_" not in flight:
        return "Nikon"
    return "KAMERA center" if "_KAMERA_" in flight and flight.split()[0].endswith("_C") else "KAMERA oblique"


def caches() -> list[tuple[str, Path, int]]:
    """(flight, image dir, frames) for every finished flight, plus the KAMERA benchmark sample."""
    done = pd.read_csv(ARCTIC / "zeroshot_throughput.csv", header=None, names=["flight", "job", "n", "sec", "rc"])
    done = done[done.rc == 0]
    found = [(r.flight, ARCTIC / "imagery" / r.flight, r.n) for r in done.itertuples()]
    return found + [("20250803_KAMERA_fl103_C (benchmark sample)", BENCH, len(list(BENCH.glob("*.jpg"))))]


def crop(image_dir: Path, row, size: int = 320) -> Image.Image:
    """The box with 2x its size of context on each side (at least 120 px), outlined, resized to size."""
    im = Image.open(image_dir / row.image_path)
    w, h = row.xmax - row.xmin, row.ymax - row.ymin
    pad = max(120, 2 * max(w, h))
    x0, y0 = max(0, int(row.xmin - pad)), max(0, int(row.ymin - pad))
    x1, y1 = min(im.width, int(row.xmax + pad)), min(im.height, int(row.ymax + pad))
    c = im.crop((x0, y0, x1, y1)).convert("RGB")
    ImageDraw.Draw(c).rectangle([row.xmin - x0, row.ymin - y0, row.xmax - x0, row.ymax - y0], outline=(255, 60, 0), width=max(2, c.width // 150))
    c.thumbnail((size, size))
    return c


def main() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "crops").mkdir(exist_ok=True)
    boxes, frames = [], []
    dirs = {}
    for flight, image_dir, n in caches():
        b = pd.read_csv(image_dir / ".prediction_cache" / "pool_predictions.csv")
        b = b.assign(flight=flight, camera=camera(flight), box_px=((b.xmax - b.xmin) * (b.ymax - b.ymin)) ** 0.5)
        boxes.append(b)
        dirs[flight] = image_dir
        frames.append({"flight": flight, "camera": camera(flight), "frames": n,
                       "frames_with_box_030": b.image_path.nunique(),
                       "frames_with_box_065": b[b.score >= 0.65].image_path.nunique(),
                       "boxes_030": len(b), "boxes_065": int((b.score >= 0.65).sum())})
    boxes = pd.concat(boxes, ignore_index=True)
    cols = ["flight", "camera", "image_path", "score", "cropmodel_label", "cropmodel_score", "box_px", "xmin", "ymin", "xmax", "ymax"]
    boxes[cols].round(3).to_csv(OUT / "boxes.csv", index=False)
    pd.DataFrame(frames).to_csv(OUT / "frames.csv", index=False)

    top = boxes.sort_values("score", ascending=False).head(N_CROPS).reset_index(drop=True)
    top["rank"] = top.index + 1
    top["crop"] = [f"rank{r:02d}.jpg" for r in top["rank"]]
    for row in top.itertuples():
        crop(dirs[row.flight], row).save(OUT / "crops" / row.crop, quality=85)
    top[["rank", "crop"] + cols].round(3).to_csv(OUT / "top_boxes.csv", index=False)

    sq = subprocess.run(["squeue", "-u", "b.weinstein", "-n", "arctic_zs", "-h", "-o", "%i,%T,%M"], capture_output=True, text=True, check=True)
    print(f"{len(boxes)} boxes, {len(frames)} flights; squeue:\n{sq.stdout}")


if __name__ == "__main__":
    main()
