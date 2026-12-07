"""Zero-shot holdout: birds production R50 (c6ecec12) missed that anchors_birdinit found, and new false boxes.

Same protocol as size_taxon_recall.py: IoU 0.3, each model at the lowest score keeping precision >= 0.854.
Gains: GT matched by anchors_birdinit above its threshold, not matched by production above its threshold.
New false boxes: anchors_birdinit boxes above threshold, unmatched to GT, with no production box above its
threshold at IoU >= 0.3. Writes contact sheets plus CSVs of every gain / false box.

    .venv/bin/python scripts/viz_birdinit_vs_prod.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from size_taxon_recall import B, Scored, iou, zero_shot_gt

A = Path(B) / "architecture_comparison"
MODELS = {
    "birdinit": A / "small_objects/scores/anchors_birdinit/threshold_sweep_anchors_birdinit_labelled_boxes.csv",
    "prod": Path(B) / "yolo26_comparison/threshold_sweep_c6ecec12_e27_labelled_boxes.csv",
}
OUT = A / "small_objects/viz_birdinit_vs_prod"
IOU, TARGET, N_SHOW, CROP = 0.3, 0.854, 30, 320
COLS = ["xmin", "ymin", "xmax", "ymax"]


def greedy_tp(p: pd.DataFrame, gt: pd.DataFrame) -> np.ndarray:
    """Per-prediction TP flag, greedy in descending score, per image (same rule as size_taxon_recall.match)."""
    tp = pd.Series(False, index=p.index)
    gidx = gt.groupby("image_path").indices
    for img, q in p.groupby("image_path"):
        if img not in gidx:
            continue
        q = q.sort_values("score", ascending=False)
        M = iou(q[COLS].to_numpy(float), gt[COLS].to_numpy(float)[gidx[img]])
        used = np.zeros(M.shape[1], bool)
        for i, idx in enumerate(q.index):
            c = np.where((M[i] >= IOU) & ~used)[0]
            if len(c):
                used[c[np.argmax(M[i][c])]] = tp[idx] = True
    return tp.to_numpy()


def overlaps(p: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
    hit = np.zeros(len(p), bool)
    oidx = other.groupby("image_path").indices
    for img, ii in p.groupby("image_path").indices.items():
        if img in oidx:
            hit[ii] = (iou(p[COLS].to_numpy(float)[ii], other[COLS].to_numpy(float)[oidx[img]]) >= IOU).any(1)
    return hit


def sheet(rows: pd.DataFrame, gt: pd.DataFrame, preds: dict, path: Path, title_col: str) -> None:
    """Crops centred on each row's box. Green = human label, orange = anchors_birdinit, magenta = production."""
    tiles = []
    for r in rows.itertuples():
        im = Image.open(next(Path(B, "imagery").glob(f"JPG_2026020*/{r.image_path}"))).convert("RGB")
        cx, cy = (r.xmin + r.xmax) / 2, (r.ymin + r.ymax) / 2
        x0, y0 = int(max(0, min(cx - CROP / 2, im.width - CROP))), int(max(0, min(cy - CROP / 2, im.height - CROP)))
        crop = im.crop((x0, y0, x0 + CROP, y0 + CROP)).resize((2 * CROP, 2 * CROP), Image.NEAREST)
        d = ImageDraw.Draw(crop)
        for df, colour, w in [(gt, "lime", 2), (preds["prod"], "magenta", 2), (preds["birdinit"], "orange", 2)]:
            for b in df[df.image_path == r.image_path].itertuples():
                d.rectangle([2 * (b.xmin - x0), 2 * (b.ymin - y0), 2 * (b.xmax - x0), 2 * (b.ymax - y0)], outline=colour, width=w)
        d.rectangle([0, 0, 2 * CROP, 22], fill="black")
        d.text((4, 4), getattr(r, title_col), fill="white")
        tiles.append(crop)
    ncol = 5
    W = 2 * CROP
    out = Image.new("RGB", (ncol * W, -(-len(tiles) // ncol) * W), "white")
    for i, t in enumerate(tiles):
        out.paste(t, ((i % ncol) * W, (i // ncol) * W))
    out.save(path, quality=90)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    gt = zero_shot_gt().reset_index(drop=True)
    gt["size_px"] = np.sqrt((gt.xmax - gt.xmin) * (gt.ymax - gt.ymin)).round().astype(int)
    images = pd.Index(gt.image_path.unique())
    raw = {k: pd.read_csv(p) for k, p in MODELS.items()}
    scored = {k: Scored(raw[k], gt, IOU, images) for k in raw}
    thr = {k: float(s.threshold(TARGET, np.ones(len(images)))) for k, s in scored.items()}
    print("thresholds at P", TARGET, thr)
    hit = {k: s.matched >= thr[k] for k, s in scored.items()}
    keep = {k: raw[k][raw[k].image_path.isin(images) & (raw[k].score >= thr[k])].reset_index(drop=True) for k in raw}

    gains = gt[hit["birdinit"] & ~hit["prod"]].assign(kind="gain")
    losses = gt[~hit["birdinit"] & hit["prod"]]
    print(f"GT {len(gt)}: birdinit {hit['birdinit'].sum()}, prod {hit['prod'].sum()}, "
          f"gains {len(gains)}, losses {len(losses)}")
    print("gains by taxon:\n", gains.taxon.value_counts().to_string())
    print("losses by taxon:\n", losses.taxon.value_counts().to_string())

    b = keep["birdinit"]
    b["tp"] = greedy_tp(b, gt)
    p = keep["prod"]
    p["tp"] = greedy_tp(p, gt)
    new_fp = b[~b.tp & ~overlaps(b, keep["prod"])].copy()
    print(f"birdinit false boxes {(~b.tp).sum()}, prod false boxes {(~p.tp).sum()}, "
          f"birdinit false boxes with no production box there {len(new_fp)}")
    new_fp["size_px"] = np.sqrt((new_fp.xmax - new_fp.xmin) * (new_fp.ymax - new_fp.ymin)).round().astype(int)

    gains["title"] = [f"{r.label}  {r.size_px}px  birdinit {s:.2f}  prod {'none' if np.isnan(q) else f'{q:.2f}'}"
                      for r, s, q in zip(gains.itertuples(), scored["birdinit"].matched[gains.index],
                                         scored["prod"].matched[gains.index])]
    new_fp["title"] = [f"birdinit {r.score:.2f}  {r.size_px}px" for r in new_fp.itertuples()]
    gains.to_csv(OUT / "gains.csv", index=False)
    losses.to_csv(OUT / "losses.csv", index=False)
    new_fp.to_csv(OUT / "new_false_boxes.csv", index=False)

    rng = np.random.default_rng(0)
    pick = lambda df: df.iloc[np.sort(rng.choice(len(df), min(N_SHOW, len(df)), replace=False))]
    sheet(pick(gains), gt, keep, OUT / "gains.jpg", "title")
    sheet(new_fp.sort_values("score", ascending=False).head(N_SHOW), gt, keep, OUT / "new_false_boxes_top.jpg", "title")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
