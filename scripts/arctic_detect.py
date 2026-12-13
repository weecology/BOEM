"""Detection-only pass of one checkpoint over Arctic frames, for arm-D round 1 and the zero-shot comparison.

Same detector call as the zero-shot pipeline (src.detection.predict, 1000 px patches, no overlap, floor 0.30), but no
classifiers: the flat crop model and H-CAST are the GPU-idle stages, and round 1 only needs boxes. Because the
pipeline adds nothing between detection and its cache, these boxes compare directly with
<flight>/.prediction_cache/pool_predictions.csv from the production detector.

Writes in chunks and skips frames already written, so a killed job resumes where it stopped. A frame with no box
gets a row with empty coordinates, so "done, nothing found" differs from "not run".

    PYTHONPATH=. uv run python scripts/arctic_detect.py --ckpt CKPT --out DIR --flight 20250731_KAMERA_fl101_C
    PYTHONPATH=. uv run python scripts/arctic_detect.py --ckpt CKPT --out DIR --frames test_sample.csv --name test_sample
"""
import argparse
from pathlib import Path

import pandas as pd

from src import detection

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
FLOOR = 0.30
CHUNK = 200


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--flight")
    parser.add_argument("--frames", type=Path, help="CSV with an image_path column of full paths")
    parser.add_argument("--name", help="output name with --frames")
    parser.add_argument("--batch-size", type=int, default=1, help="whole frames per batch, as in the zero-shot pipeline; 16 OOMs at 64 GB")
    args = parser.parse_args()

    if args.flight:
        frames = sorted(str(p) for p in (ARCTIC / "imagery" / args.flight).iterdir() if p.is_symlink())
        name = args.flight
    else:
        frames = pd.read_csv(args.frames).image_path.tolist()
        name = args.name
    out = args.out / f"{name}.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out).frame) if out.exists() else set()
    todo = [f for f in frames if f not in done]
    print(f"{name}: {len(frames)} frames, {len(done)} done, {len(todo)} to run; ckpt {args.ckpt}", flush=True)

    model = detection.load(args.ckpt, score_thresh=FLOOR)
    # One flight per predict call: DeepForest's batch strategy lays out every frame's patch grid from one frame's
    # size, so mixing KAMERA (12768 x 9564) and Nikon (8256 x 5504) frames shifts the Nikon boxes by whole patches
    # (smoke 55545892). A flight has one camera and one frame size.
    by_flight = pd.Series(todo).groupby(pd.Series(todo).map(lambda f: Path(f).parent.name)).agg(list)
    chunks = [frames_[i:i + CHUNK] for frames_ in by_flight for i in range(0, len(frames_), CHUNK)]
    n_done = len(done)
    for chunk in chunks:
        boxes = detection.predict(model, chunk, patch_size=1000, patch_overlap=0, batch_size=args.batch_size, workers=7)
        boxes = pd.DataFrame() if boxes is None else boxes[boxes.score >= FLOOR]
        by_name = {Path(f).name: f for f in chunk}
        boxes = boxes.assign(frame=boxes.image_path.map(by_name)) if len(boxes) else pd.DataFrame(columns=["frame"])
        empty = pd.DataFrame({"frame": [f for f in chunk if f not in set(boxes.frame)]})
        rows = pd.concat([boxes, empty], ignore_index=True)
        rows["image_path"] = rows.frame.map(lambda f: Path(f).name)
        cols = ["frame", "image_path", "xmin", "ymin", "xmax", "ymax", "score"]
        rows.reindex(columns=cols).to_csv(out, mode="a", header=not out.exists(), index=False)
        n_done += len(chunk)
        print(f"{name}: {n_done}/{len(frames)} frames, {len(boxes)} boxes in chunk", flush=True)


if __name__ == "__main__":
    main()
