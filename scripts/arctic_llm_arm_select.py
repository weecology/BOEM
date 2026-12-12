"""Arm D (LLM-assisted annotation), round 0: choose frames and cut a crop of every cached box for review.

Frames: 300 drawn at random (seed 20261212) from frames on finished, non-test flights with a zero-shot
box >= 0.65 (the Gulf gate). Every cached box >= 0.30 in those frames is cropped with context, so the
review covers all model proposals in the frame, not only the confident one.

    uv run python scripts/arctic_llm_arm_select.py
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
OUT = ARCTIC / "experiments" / "llm_arm" / "round_0"
TEST = ("fl102", "_207_", "_210_")
N_FRAMES, GATE, SEED = 300, 0.65, 20261212


def crop(image: Image.Image, r, size: int = 150) -> Image.Image:
    w, h = r.xmax - r.xmin, r.ymax - r.ymin
    pad = max(60, 1.5 * max(w, h))
    x0, y0 = max(0, int(r.xmin - pad)), max(0, int(r.ymin - pad))
    c = image.crop((x0, y0, min(image.width, int(r.xmax + pad)), min(image.height, int(r.ymax + pad))))
    ImageDraw.Draw(c).rectangle([r.xmin - x0, r.ymin - y0, r.xmax - x0, r.ymax - y0], outline=(255, 60, 0), width=max(2, c.width // 80))
    c.thumbnail((size, size))
    return c


def main() -> None:
    done = pd.read_csv(ARCTIC / "zeroshot_throughput.csv", header=None, names=["flight", "job", "n", "sec", "rc"])
    flights = [f for f in done[done.rc == 0].flight if not any(t in f for t in TEST)]
    boxes = pd.concat([pd.read_csv(ARCTIC / "imagery" / f / ".prediction_cache" / "pool_predictions.csv").assign(flight=f) for f in flights])
    frames = boxes.groupby(["flight", "image_path"]).score.max().reset_index()
    frames = frames[frames.score >= GATE].sample(N_FRAMES, random_state=SEED)
    sel = boxes.merge(frames[["flight", "image_path"]]).sort_values(["flight", "image_path", "score"], ascending=[True, True, False])
    sel = sel.reset_index(drop=True)
    sel["box_id"] = [f"b{i:05d}" for i in range(len(sel))]
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    for (flight, image_path), g in sel.groupby(["flight", "image_path"]):
        image = Image.open(ARCTIC / "imagery" / flight / image_path).convert("RGB")
        for r in g.itertuples():
            crop(image, r).save(OUT / "crops" / f"{r.box_id}.jpg", quality=85)
    cols = ["box_id", "flight", "image_path", "xmin", "ymin", "xmax", "ymax", "score", "cropmodel_label", "cropmodel_score"]
    sel[cols].to_csv(OUT / "boxes_to_review.csv", index=False)
    print(f"{len(frames)} frames, {len(sel)} boxes; frames per flight:\n{frames.flight.value_counts()}")


if __name__ == "__main__":
    main()
