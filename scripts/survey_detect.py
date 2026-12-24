"""Detection-only pass of one checkpoint over one folder of a chunk (scripts/ingest.py detect stage).

Same detector call as the pipeline (src.detection.predict, 1000 px patches, no overlap), boxes kept down to a 0.30 floor
so the keep/delete gate can be raised later without re-predicting. A frame with no box gets a row with empty coordinates,
so "done, nothing found" differs from "not run". Writes in blocks and skips frames already written, so a killed job
resumes. One folder per job: DeepForest lays out every frame's patch grid from one frame's size, so frames of
different cameras must not share a predict call.

    PYTHONPATH=. uv run python scripts/survey_detect.py --ckpt CKPT --frames CHUNK.csv --folder DIR --out OUT_DIR
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from src import detection

FLOOR = 0.30
BLOCK = 200


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--frames", type=Path, required=True, help="chunk CSV with a local_path column")
    p.add_argument("--folder", required=True, help="the chunk folder this job covers")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    a = p.parse_args()

    frames = sorted(f for f in pd.read_csv(a.frames).local_path if str(Path(f).parent) == a.folder)
    assert frames, f"no chunk frames in {a.folder}"
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"{hashlib.md5(a.folder.encode()).hexdigest()[:10]}.csv"
    done = set(pd.read_csv(out).frame) if out.exists() else set()
    todo = [f for f in frames if f not in done]
    print(f"{a.folder}: {len(frames)} frames, {len(done)} done, {len(todo)} to run -> {out}; ckpt {a.ckpt}", flush=True)

    model = detection.load(a.ckpt, score_thresh=FLOOR)
    n_done = len(done)
    for block in [todo[i:i + BLOCK] for i in range(0, len(todo), BLOCK)]:
        boxes = detection.predict(model, block, patch_size=1000, patch_overlap=0, batch_size=a.batch_size, workers=7)
        boxes = pd.DataFrame() if boxes is None else boxes[boxes.score >= FLOOR]
        by_name = {Path(f).name: f for f in block}
        boxes = boxes.assign(frame=boxes.image_path.map(by_name)) if len(boxes) else pd.DataFrame(columns=["frame"])
        empty = pd.DataFrame({"frame": [f for f in block if f not in set(boxes.frame)]})
        rows = pd.concat([boxes, empty], ignore_index=True)
        rows["image_path"] = rows.frame.map(lambda f: Path(f).name)
        rows.reindex(columns=["frame", "image_path", "xmin", "ymin", "xmax", "ymax", "score"]).to_csv(
            out, mode="a", header=not out.exists(), index=False)
        n_done += len(block)
        print(f"{n_done}/{len(frames)} frames, {len(boxes)} boxes in block", flush=True)


if __name__ == "__main__":
    main()
