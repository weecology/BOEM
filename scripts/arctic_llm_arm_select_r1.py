"""Arm D (LLM-assisted annotation), round k >= 1: choose frames from the arm-D detections and build pass-1 review sheets.

Same design as round 0 (scripts/arctic_llm_arm_select.py), but proposals come from the round-0 fine-tune
(arm-D-llm_afecd4ee, scripts/arctic_detect.py over the 23 held-in flights) instead of the zero-shot caches.
Round k uses round_k/predictions (the round k-1 checkpoint). Frames: 300 at random from held-in frames with an
arm-D box >= 0.65, excluding every frame reviewed in rounds 0..k-1. Every arm-D box >= 0.30 in those frames is
reviewed. Seeds: round 1 20261214 (as run), round 2 20261218.

Writes round_k/boxes_to_review.csv, round_k/crops/<box_id>.jpg (150 px with context and a drawn box, as in
round 0) and SHEET_DIR/sheet_NN.jpg, 100 crops to a sheet: sheet k, tile i = row k*100+i.

    uv run python scripts/arctic_llm_arm_select_r1.py SHEET_DIR [ROUND]
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from arctic_llm_arm_select import crop

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
LLM = ARCTIC / "experiments" / "llm_arm"
N_FRAMES, GATE, TILE, GRID = 300, 0.65, 150, 10
SEEDS = {1: 20261214, 2: 20261218}


def sheet(paths: list[Path], first: int) -> Image.Image:
    s = Image.new("RGB", (GRID * TILE, GRID * TILE), "white")
    draw = ImageDraw.Draw(s)
    for i, p in enumerate(paths):
        x, y = (i % GRID) * TILE, (i // GRID) * TILE
        s.paste(Image.open(p), (x, y))
        draw.text((x + 2, y + 2), str(first + i), fill=(255, 255, 0))
    return s


def main(sheet_dir: Path, round_k: int) -> None:
    OUT = LLM / f"round_{round_k}"
    test = set((ARCTIC / "test_flights.txt").read_text().split())
    seen = set(pd.concat(pd.read_csv(LLM / f"round_{k}" / "labels.csv").image_path for k in range(round_k)))
    boxes = pd.concat(pd.read_csv(p) for p in sorted((OUT / "predictions").glob("*.csv"))).dropna(subset=["score"])
    boxes["flight"] = boxes.frame.map(lambda f: Path(f).parent.name)
    assert not boxes.flight.isin(test).any()
    boxes = boxes[~boxes.image_path.isin(seen)]
    frames = boxes.groupby(["flight", "image_path"]).score.max().reset_index()
    frames = frames[frames.score >= GATE].sample(N_FRAMES, random_state=SEEDS[round_k])
    sel = boxes.merge(frames[["flight", "image_path"]]).sort_values(["flight", "image_path", "score"], ascending=[True, True, False])
    sel = sel.reset_index(drop=True)
    sel["box_id"] = [f"r{round_k}b{i:05d}" for i in range(len(sel))]

    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    for (flight, image_path), g in sel.groupby(["flight", "image_path"]):
        image = Image.open(ARCTIC / "imagery" / flight / image_path).convert("RGB")
        for r in g.itertuples():
            crop(image, r).save(OUT / "crops" / f"{r.box_id}.jpg", quality=85)
    sel[["box_id", "flight", "image_path", "xmin", "ymin", "xmax", "ymax", "score"]].to_csv(OUT / "boxes_to_review.csv", index=False)

    sheet_dir.mkdir(parents=True, exist_ok=True)
    crops = [OUT / "crops" / f"{b}.jpg" for b in sel.box_id]
    for k in range(0, len(crops), GRID * GRID):
        sheet(crops[k:k + GRID * GRID], k).save(sheet_dir / f"sheet_{k // 100:02d}.jpg", quality=90)
    print(f"{len(frames)} frames, {len(sel)} boxes, {-(-len(sel) // 100)} sheets; frames per flight:\n{frames.flight.value_counts()}")


if __name__ == "__main__":
    Image.MAX_IMAGE_PIXELS = None
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1)
