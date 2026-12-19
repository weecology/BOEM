"""Arm E: random Arctic tiles, all labelled empty, no review.

Animals are rare in Arctic frames, so a random tile is almost surely empty. One random 1000 px grid tile per
frame, frames drawn uniformly from the held-in flights (test flights excluded), split by frame. Fine-tuning on
these plus Gulf replay asks whether plain empties cut ice false positives without costing recall (LS 226).

    uv run python scripts/arctic_empty_arm.py [N_TRAIN N_VAL]

Writes tiles/, train.csv and val.csv under arctic/experiments/empty_arm/round_0/ in the layout
scripts/arctic_finetune_detector.py reads (empties as 0,0,0,0).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
OUT = ARCTIC / "experiments" / "empty_arm" / "round_0"
T, SEED = 1000, 20261219


def main() -> None:
    n_train, n_val = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (2000, 500)
    test = set((ARCTIC / "test_flights.txt").read_text().split())
    flights = sorted(d for d in (ARCTIC / "imagery").iterdir() if d.is_dir() and d.name not in test and d.name != "reports")
    frames = [p for d in flights for p in sorted(d.iterdir()) if p.is_symlink()]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(frames), n_train + n_val, replace=False)
    print(f"{len(frames)} held-in frames in {len(flights)} flights; drawing {len(pick)}", flush=True)

    (OUT / "tiles").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, k in enumerate(pick):
        frame = frames[k]
        img = Image.open(frame)
        w, h = img.size
        x0, y0 = int(rng.integers(0, w // T)) * T, int(rng.integers(0, h // T)) * T
        name = f"{frame.parent.name}_{frame.stem}_{x0}_{y0}.png"
        img.crop((x0, y0, x0 + T, y0 + T)).convert("RGB").save(OUT / "tiles" / name)
        rows.append(dict(image_path=name, flight=frame.parent.name, source_image=frame.name, kind="random_empty",
                         split="train" if i < n_train else "val", xmin=0.0, ymin=0.0, xmax=0.0, ymax=0.0,
                         label="Object", empty_image=True))
        if i % 200 == 0:
            print(i, flush=True)
    df = pd.DataFrame(rows)
    for split in ("train", "val"):
        df[df.split == split].to_csv(OUT / f"{split}.csv", index=False)
    print(df.groupby(["split", "flight"]).size().unstack(0).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
