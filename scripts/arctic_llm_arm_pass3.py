"""Arm D pass 3 (any round): context crops of every Animal candidate from passes 1-2, 25 to a sheet.

Each tile is a crop of about 6x the box (at least 240 px) with the box drawn in red, resized to 290 px,
so the reviewer can tell seal from melt hole, beluga from ice, and bird from glint by the surroundings.
Frames with more than FLOCK candidates are left out of the sheets and get one overview crop each
(flock_<n>.jpg), because a flock is judged as a whole. Sheet k, tile i = row k*25+i of pass3_queue.csv.

    uv run python scripts/arctic_llm_arm_pass3.py ROUND SCRATCH_DIR    # ROUND = round_1, ...
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
R = ARCTIC / "experiments" / "llm_arm" / sys.argv[1]
TILE, GRID, FLOCK = 300, 5, 40


def context(image: Image.Image, r) -> Image.Image:
    half = max(120, 3 * max(r.xmax - r.xmin, r.ymax - r.ymin))
    cx, cy = (r.xmin + r.xmax) / 2, (r.ymin + r.ymax) / 2
    x0, y0 = int(cx - half), int(cy - half)
    c = image.crop((x0, y0, int(cx + half), int(cy + half)))
    ImageDraw.Draw(c).rectangle((r.xmin - x0 - 2, r.ymin - y0 - 2, r.xmax - x0 + 2, r.ymax - y0 + 2), outline="red", width=2)
    return c.resize((TILE - 10, TILE - 10), Image.LANCZOS)


def main(out: Path) -> None:
    b = pd.read_csv(R / "pass1_boxes.csv")
    p2 = pd.read_csv(R / "pass2_queue.csv").set_index("box_id").pass2
    b["pass2"] = b.box_id.map(p2)
    cand = b[(b.pass1 == "Animal") | b.pass2.isin(["Animal", "Context"])]
    n = cand.groupby("image_path").box_id.transform("size")
    out.mkdir(parents=True, exist_ok=True)
    for k, (key, g) in enumerate(cand[n > FLOCK].groupby(["flight", "image_path"])):
        image = Image.open(ARCTIC / "imagery" / key[0] / key[1]).convert("RGB")
        x0, y0, x1, y1 = g.xmin.min() - 200, g.ymin.min() - 200, g.xmax.max() + 200, g.ymax.max() + 200
        c = image.crop((int(x0), int(y0), int(x1), int(y1)))
        c.thumbnail((1600, 1600))
        c.save(out / f"flock_{k}.jpg", quality=90)
        print("flock", k, key[1], len(g), "candidates")
    q = cand[n <= FLOCK].reset_index(drop=True)
    q.to_csv(R / "pass3_queue.csv", index=False)
    tiles = {}
    for (flight, image_path), g in q.groupby(["flight", "image_path"]):
        image = Image.open(ARCTIC / "imagery" / flight / image_path).convert("RGB")
        tiles.update({i: context(image, r) for i, r in zip(g.index, g.itertuples())})
    per = GRID * GRID
    for s in range(0, len(q), per):
        sheet = Image.new("RGB", (GRID * TILE, GRID * TILE), "white")
        d = ImageDraw.Draw(sheet)
        for i in range(s, min(s + per, len(q))):
            k = i - s
            x, y = (k % GRID) * TILE, (k // GRID) * TILE
            sheet.paste(tiles[i], (x + 5, y + 12))
            d.text((x + 3, y), f"{k} {q.score[i]:.2f} {int(q.w[i])}x{int(q.h[i])} {q.flight[i][9:]}", fill="black")
        sheet.save(out / f"p3_{s // per:02d}.jpg", quality=88)
    print(len(q), "queued,", -(-len(q) // per), "sheets")


if __name__ == "__main__":
    main(Path(sys.argv[2]))
