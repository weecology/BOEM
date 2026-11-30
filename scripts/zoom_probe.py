"""Zoom probe: how detection recall changes when the same validation birds are shown larger.

For each zoom k, every sampled validation tile is covered by a grid of (1000/k) px windows, each resized
to 1000 px, so all birds appear k times larger. A box is kept in a window if at least half of it lies
inside, and is then clipped to the window. Same tile sample (seed 0) for every checkpoint. Images go to
node-local disk as JPEG q95 at every zoom, including 1x, so encoding is the same at every level.

Writes <out>/gt_zoom{k}.csv (with native_size = sqrt area before zoom) and <out>/preds_zoom{k}.csv
(scores >= 0.05). Scoring at matched precision is done offline (scripts/zoom_probe.py --score).

    python scripts/zoom_probe.py <checkpoint.ckpt> <out_dir> [--n-tiles 3000]
    python scripts/zoom_probe.py --score <out_dir> [<out_dir> ...]
"""
import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))

CROPS = Path("/blue/ewhite/b.weinstein/BOEM/training/crops")
VAL = CROPS / "test_max_empty_0_25.csv"
ZOOMS = [1.0, 1.5, 2.0, 3.0]
TILE = 1000
FLOOR = 0.05
BINS, LABELS = [0, 16, 32, 64, 128, 1e5], ["<16", "16-32", "32-64", "64-128", ">128"]


def sample_tiles(n: int) -> pd.DataFrame:
    gt = pd.read_csv(VAL, low_memory=False)
    tiles = pd.Series(gt.image_path.unique()).sample(n, random_state=0)
    gt = gt[gt.image_path.isin(tiles)]
    boxes = gt[(gt.xmax > gt.xmin) & (gt.ymax > gt.ymin)][["image_path", "xmin", "ymin", "xmax", "ymax"]]
    return tiles.tolist(), boxes


def windows(w: int, h: int, k: float):
    """Grid of square windows of side min(w,h,TILE/k) covering the tile (overlapping when k is not an integer)."""
    c = min(round(TILE / k), w, h)
    starts = lambda L: np.linspace(0, L - c, max(math.ceil(L / c - 0.01), 1)).round().astype(int)
    return [(x, y, c) for x in starts(w) for y in starts(h)]


def build(tiles, boxes, k: float, root: Path) -> pd.DataFrame:
    rows = []
    by = dict(tuple(boxes.groupby("image_path")))
    for t in tiles:
        img = Image.open(CROPS / t).convert("RGB")
        b = by.get(t, pd.DataFrame(columns=["xmin", "ymin", "xmax", "ymax"]))
        for x, y, c in windows(*img.size, k):
            name = f"{Path(t).stem}_z{k}_{x}_{y}.jpg"
            img.crop((x, y, x + c, y + c)).resize((TILE, TILE), Image.BILINEAR).save(root / name, quality=95)
            s = TILE / c
            cx0, cy0 = b.xmin.clip(x, x + c), b.ymin.clip(y, y + c)
            cx1, cy1 = b.xmax.clip(x, x + c), b.ymax.clip(y, y + c)
            area = (b.xmax - b.xmin) * (b.ymax - b.ymin)
            keep = (cx1 - cx0) * (cy1 - cy0) >= 0.5 * area
            rows.append(pd.DataFrame({
                "image_path": name,
                "xmin": (cx0[keep] - x) * s, "ymin": (cy0[keep] - y) * s,
                "xmax": (cx1[keep] - x) * s, "ymax": (cy1[keep] - y) * s,
                "native_size": np.sqrt(area[keep]), "label": "Object"}))
            if not keep.any():  # empty window: one empty-frame row so predict_file sees the image
                rows.append(pd.DataFrame({"image_path": [name], "xmin": [0.0], "ymin": [0.0], "xmax": [0.0],
                                          "ymax": [0.0], "native_size": [np.nan], "label": ["Object"]}))
    return pd.concat(rows, ignore_index=True)


def predict(ckpt: str, out: Path, n_tiles: int) -> None:
    from src import detection
    m = detection.load(ckpt)  # re-applies the checkpoint's recorded input size (c6ecec12: 800/1333 = production)
    m.config["workers"], m.config["batch_size"] = 8, 32
    m.model.score_thresh = m.config.score_thresh = FLOOR
    m.create_trainer(accelerator="gpu", devices=1, strategy="auto", logger=False)
    print(f"{ckpt}\ninput resize {detection.input_size(m)}", flush=True)
    tiles, boxes = sample_tiles(n_tiles)
    out.mkdir(parents=True, exist_ok=True)
    for k in ZOOMS:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as root:
            gt = build(tiles, boxes, k, Path(root))
            csv = Path(root) / "gt.csv"
            gt.to_csv(csv, index=False)
            preds = m.predict_file(csv_file=str(csv), root_dir=root)
        preds["image_path"] = preds.image_path.map(lambda p: Path(p).name)
        gt.to_csv(out / f"gt_zoom{k}.csv", index=False)
        preds[["image_path", "xmin", "ymin", "xmax", "ymax", "score"]].to_csv(out / f"preds_zoom{k}.csv", index=False)
        print(f"zoom {k}: {gt.image_path.nunique():,} windows, {gt.native_size.notna().sum():,} boxes, "
              f"{len(preds):,} preds >= {FLOOR}", flush=True)


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    inter = ix * iy
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter)


def match(preds: pd.DataFrame, gt: pd.DataFrame, thr: float):
    """Greedy one-to-one matching in descending score -> preds with tp, gt with matched_score."""
    gt = gt.reset_index(drop=True)
    matched = np.full(len(gt), np.nan)
    gb = {k: g for k, g in gt.groupby("image_path")}
    out = []
    for img, p in preds.groupby("image_path"):
        p = p.sort_values("score", ascending=False)
        tp = np.zeros(len(p), bool)
        if img in gb:
            g = gb[img]
            M = iou(p[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float), g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float))
            used = np.zeros(len(g), bool)
            for i in range(len(p)):
                c = np.where((M[i] >= thr) & ~used)[0]
                if len(c):
                    j = c[np.argmax(M[i][c])]
                    used[j] = tp[i] = True
                    matched[g.index[j]] = p.score.iloc[i]
        out.append(p.assign(tp=tp))
    return pd.concat(out, ignore_index=True), gt.assign(matched_score=matched)


def recall_at_precision(pr, g, target):
    s = pr.sort_values("score", ascending=False)
    prec = s.tp.cumsum().to_numpy() / np.arange(1, len(s) + 1)
    ok = np.where(prec >= target)[0]
    if not len(ok):
        return np.nan, pd.Series(False, index=g.index)
    th = s.score.iloc[ok.max()]
    return th, g.matched_score >= th


def score(dirs: list[str], targets=(0.90, 0.95)) -> pd.DataFrame:
    rows = []
    for d in map(Path, dirs):
        for k in ZOOMS:
            gt = pd.read_csv(d / f"gt_zoom{k}.csv")
            preds = pd.read_csv(d / f"preds_zoom{k}.csv")
            gt = gt[gt.native_size.notna()]
            gt["bin"] = pd.cut(gt.native_size, BINS, labels=LABELS)
            for thr in (0.3, 0.4):
                pr, g = match(preds, gt, thr)
                for P in targets:
                    th, hit = recall_at_precision(pr, g, P)
                    r = dict(model=d.name, zoom=k, iou=thr, precision=P, thresh=th, recall=hit.mean())
                    r.update({f"native {b}": hit[g.bin == b].mean() for b in LABELS})
                    rows.append(r)
    df = pd.DataFrame(rows)
    base = df[df.zoom == 1.0].set_index(["model", "iou", "precision"]).recall
    df["retention"] = df.recall / df.set_index(["model", "iou", "precision"]).index.map(base)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--n-tiles", type=int, default=3000)
    ap.add_argument("--score", nargs="+")
    a = ap.parse_args()
    if a.score:
        df = score(a.score)
        pd.set_option("display.width", 250)
        pd.set_option("display.precision", 3)
        print(df.sort_values(["iou", "precision", "model", "zoom"]).to_string(index=False))
        df.to_csv(Path(a.score[0]).parent / "zoom_probe_summary.csv", index=False)
    else:
        predict(a.checkpoint, Path(a.out), a.n_tiles)
