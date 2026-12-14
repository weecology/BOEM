"""Arm D pass 2 (any round): tight, upscaled crops of the boxes pass 1 left Uncertain, 100 to a sheet.

Pass 1 (150 px crops with wide context, `pass1.csv`) settled 1,759 of 3,886 boxes; the rest are small
(median 17 px) and need magnification. Each tile here is a ~3x upscale of the box with a 20 px margin
and no drawn rectangle, so the object itself is visible. Sheet k, tile i = row k*100+i of pass2_queue.csv.

    uv run python scripts/arctic_llm_arm_pass2.py ROUND SCRATCH_DIR    # ROUND = round_0, round_1, ...
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
R = ARCTIC / "experiments" / "llm_arm" / sys.argv[1]
TILE, GRID = 150, 10


def tight(image: Image.Image, r) -> Image.Image:
    pad = max(20, 0.6 * max(r.xmax - r.xmin, r.ymax - r.ymin))
    c = image.crop((int(r.xmin - pad), int(r.ymin - pad), int(r.xmax + pad), int(r.ymax + pad)))
    return c.resize((TILE - 10, TILE - 10), Image.LANCZOS)


def main(out: Path) -> None:
    b = pd.read_csv(R / "pass1_boxes.csv")
    q = b[b.pass1 == "Uncertain"].reset_index(drop=True)
    q.to_csv(R / "pass2_queue.csv", index=False)
    tiles = {}
    for (flight, image_path), g in q.groupby(["flight", "image_path"]):
        image = Image.open(ARCTIC / "imagery" / flight / image_path).convert("RGB")
        tiles.update({i: tight(image, r) for i, r in zip(g.index, g.itertuples())})
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(q), GRID * GRID):
        sheet = Image.new("RGB", (GRID * TILE, GRID * TILE), "white")
        d = ImageDraw.Draw(sheet)
        for i in range(s, min(s + GRID * GRID, len(q))):
            k = i - s
            x, y = (k % GRID) * TILE, (k // GRID) * TILE
            sheet.paste(tiles[i], (x + 5, y + 12))
            d.text((x + 3, y), f"{k} {q.score[i]:.2f} {int(q.xmax[i]-q.xmin[i])}px", fill="black")
        sheet.save(out / f"p2_{s // 100:02d}.jpg", quality=88)
    print(len(q), "queued,", -(-len(q) // 100), "sheets")


if __name__ == "__main__":
    main(Path(sys.argv[2]))
