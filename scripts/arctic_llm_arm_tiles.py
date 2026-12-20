"""Arm D (any round): cut 1000 px training tiles from the LLM-reviewed frames (labels.csv).

Positives: one window per cluster of Animal boxes, centred on the first uncovered animal; every
Animal box with >=50% of its area inside is a label. Hard negatives: grid tiles holding at least
one FalsePositive box. Plain water: grid tiles with no proposal at all (1 per 2 hard negatives).
A tile touching any Uncertain box is dropped, because an unlabeled animal in a training tile
teaches the detector to suppress it. Frames are split 80/20 train/val by a hash of the file name.

    uv run python scripts/arctic_llm_arm_tiles.py ROUND    # round_0, round_1, ...
    uv run python scripts/arctic_llm_arm_tiles.py /abs/dir # human arms: arms/round_k/<arm>

Writes tiles/, train.csv and val.csv under arctic/experiments/llm_arm/ROUND/, in the Gulf crops
CSV layout (image_path, xmin, ymin, xmax, ymax, label, empty_image; empties as 0,0,0,0).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
R = Path(sys.argv[1]) if "/" in sys.argv[1] else ARCTIC / "experiments" / "llm_arm" / sys.argv[1]  # round name, or any dir with labels.csv
T, SEED = 1000, 20261212


def inside(boxes: pd.DataFrame, x0: int, y0: int) -> np.ndarray:
    """Fraction of each box's area inside the tile at (x0, y0)."""
    w = (np.minimum(boxes.xmax, x0 + T) - np.maximum(boxes.xmin, x0)).clip(0)
    h = (np.minimum(boxes.ymax, y0 + T) - np.maximum(boxes.ymin, y0)).clip(0)
    return (w * h / ((boxes.xmax - boxes.xmin) * (boxes.ymax - boxes.ymin))).to_numpy()


def frame_tiles(g: pd.DataFrame, width: int, height: int, rng) -> list[tuple]:
    """(kind, x0, y0, label rows) for one frame."""
    animals, unc = g[g.verdict == "Animal"], g[g.verdict == "Uncertain"]
    out, covered = [], set()
    for i, a in animals.iterrows():
        if i in covered:
            continue
        cx, cy = (a.xmin + a.xmax) / 2, (a.ymin + a.ymax) / 2
        x0, y0 = int(np.clip(cx - T / 2, 0, width - T)), int(np.clip(cy - T / 2, 0, height - T))
        f = inside(animals, x0, y0)
        covered |= set(animals.index[f > 0])
        if (inside(unc, x0, y0) > 0).any():
            continue
        out.append(("animal", x0, y0, animals[f >= 0.5]))
    grid = [(x, y) for x in range(0, width - T + 1, T) for y in range(0, height - T + 1, T)]
    neg, water = [], []
    for x0, y0 in grid:
        f = inside(g, x0, y0)
        if not (f > 0).any():
            water.append((x0, y0))
        elif (g.verdict[f > 0] == "FalsePositive").all():
            neg.append((x0, y0))
    out += [("hard_negative", x, y, None) for x, y in neg]
    k = min(len(water), max(1, len(neg) // 2))
    out += [("water", *water[i], None) for i in rng.choice(len(water), k, replace=False)]
    return out


def main() -> None:
    labels = pd.read_csv(R / "labels.csv")
    (R / "tiles").mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for (flight, image_path), g in labels.groupby(["flight", "image_path"]):
        image = Image.open(ARCTIC / "imagery" / flight / image_path).convert("RGB")
        split = "val" if int(hashlib.md5(image_path.encode()).hexdigest(), 16) % 5 == 0 else "train"
        for kind, x0, y0, ann in frame_tiles(g.reset_index(drop=True), *image.size, rng):
            name = f"{Path(image_path).stem}_{x0}_{y0}.png"
            image.crop((x0, y0, x0 + T, y0 + T)).save(R / "tiles" / name)
            base = dict(image_path=name, flight=flight, source_image=image_path, kind=kind, split=split)
            if ann is None or ann.empty:
                rows.append(base | dict(xmin=0, ymin=0, xmax=0, ymax=0, label="Object", species="", empty_image=True))
                continue
            for a in ann.itertuples():
                rows.append(base | dict(xmin=max(0, a.xmin - x0), ymin=max(0, a.ymin - y0), xmax=min(T, a.xmax - x0),
                                        ymax=min(T, a.ymax - y0), label="Object", species=a.species, empty_image=False))
    df = pd.DataFrame(rows)
    for split in ("train", "val"):
        df[df.split == split].to_csv(R / f"{split}.csv", index=False)
    tiles = df.drop_duplicates("image_path")
    print(tiles.groupby(["split", "kind"]).size().unstack(fill_value=0))
    print("animal boxes:", df[~df.empty_image].groupby("split").size().to_dict())


if __name__ == "__main__":
    main()
