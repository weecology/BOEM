"""Recall at matched precision by GT box size and taxon group, for several detectors side by side.

ZERO-SHOT: the pinned holdout flights, scored from threshold_sweep.py's *_labelled_boxes.csv (raw boxes >= 0.01).
VALIDATION: test_max_empty_0_25.csv, scored from eval_detection_checkpoint.py's *_predictions.csv.
Greedy one-to-one matching in descending score. The threshold is the lowest score at which cumulative precision
still reaches the target. The first model of each set is the reference: differences come with a paired
frame bootstrap 95% CI (the same resampled frames for both models).

    python scripts/size_taxon_recall.py --zs base=a_labelled_boxes.csv aux=b_labelled_boxes.csv \
        --val base=a_predictions.csv aux=b_predictions.csv --out summary
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

B = "/blue/ewhite/b.weinstein/BOEM"
HOLDOUT = ["JPG_20260202_141900", "JPG_20260201_134000"]
BINS, SIZES = [0, 16, 32, 64, 128, np.inf], ["<16", "16-32", "32-64", "64-128", ">128"]
TAXA = {
    "dolphins": ["Delphinidae", "Tursiops"],
    "rays/sharks": ["Chondrichthyes", "Myliobatiformes", "Elasmobranchii"],
    "turtles": ["Testudines", "Chelonioidea", "Caretta"],
    "gulls/terns": ["Larus", "Laridae", "Thalasseus", "Sterninae", "Leucophaeus", "Chroicocephalus", "Rynchops"],
    "gannets": ["Morus"],
    "pelicans": ["Pelecanus"],
}


def taxon(label: str) -> str:
    return next((g for g, keys in TAXA.items() if any(label.startswith(k) for k in keys)), "other birds")


def zero_shot_gt() -> pd.DataFrame:
    frames = [d[d.flight_name == f] for f in HOLDOUT
              for d in map(pd.read_csv, glob.glob(f"{B}/annotations/*/{f}/*.csv"))]
    g = pd.concat(frames, ignore_index=True)
    g = g[(g.xmax > g.xmin) & (g.ymax > g.ymin) & (g.label != "FalsePositive")]
    return g.assign(image_path=g.image_path.map(os.path.basename), taxon=g.label.map(taxon))


def validation_gt() -> pd.DataFrame:
    g = pd.read_csv(f"{B}/training/crops/test_max_empty_0_25.csv")
    g = g[(g.empty_image != True) & (g.xmax > g.xmin) & (g.ymax > g.ymin)]
    return g.assign(taxon="all")


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    inter = ix * iy
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter)


def match(preds: pd.DataFrame, gt: pd.DataFrame, thr: float):
    """-> (pred image, score, tp) and per-GT matched score (nan if never matched)."""
    cols = ["xmin", "ymin", "xmax", "ymax"]
    matched = np.full(len(gt), np.nan)
    gidx = gt.groupby("image_path").indices
    out = []
    for img, p in preds.groupby("image_path"):
        p = p.sort_values("score", ascending=False)
        tp = np.zeros(len(p), bool)
        if img in gidx:
            gi = gidx[img]
            M = iou(p[cols].to_numpy(float), gt[cols].to_numpy(float)[gi])
            used = np.zeros(len(gi), bool)
            for i in range(len(p)):
                c = np.where((M[i] >= thr) & ~used)[0]
                if len(c):
                    j = c[np.argmax(M[i][c])]
                    used[j] = tp[i] = True
                    matched[gi[j]] = p.score.iloc[i]
        out.append(pd.DataFrame({"image_path": img, "score": p.score.to_numpy(), "tp": tp}))
    return pd.concat(out, ignore_index=True), matched


class Scored:
    """One model's matches, sorted once, so bootstrap resamples are a weighted cumulative sum."""

    def __init__(self, preds, gt, thr, images):
        pr, self.matched = match(preds[preds.image_path.isin(images)], gt, thr)
        pr = pr.sort_values("score", ascending=False)
        self.score, self.tp = pr.score.to_numpy(), pr.tp.to_numpy()
        self.pimg = images.get_indexer(pr.image_path)

    def threshold(self, target, w):
        pw = w[self.pimg]
        prec = np.cumsum(pw * self.tp) / np.maximum(np.cumsum(pw), 1e-9)
        ok = np.where(prec >= target)[0]
        return self.score[ok.max()] if len(ok) else np.inf

    def hits(self, target, w):
        return self.matched >= self.threshold(target, w)


def empty_tiles() -> set:
    g = pd.read_csv(f"{B}/training/crops/test_max_empty_0_25.csv", low_memory=False)
    return set(g.image_path) - set(g[(g.xmax > g.xmin) & (g.ymax > g.ymin)].image_path)


def evaluate(models: dict, gt: pd.DataFrame, target: float, set_name: str, n_boot: int, seed=0) -> pd.DataFrame:
    gt = gt.reset_index(drop=True)
    gt["size"] = pd.cut(np.sqrt((gt.xmax - gt.xmin) * (gt.ymax - gt.ymin)), BINS, labels=SIZES, right=False)
    images = pd.Index(gt.image_path.unique())
    gimg = images.get_indexer(gt.image_path)
    groups = {"all": np.ones(len(gt), bool)}
    groups |= {f"size {s}": (gt["size"] == s).to_numpy() for s in SIZES}
    if gt.taxon.nunique() > 1:
        groups |= {f"taxon {t}": (gt.taxon == t).to_numpy() for t in [*TAXA, "other birds"]}
    if set_name == "VALIDATION":
        density = gt.groupby("image_path").image_path.transform("size").to_numpy()
        small = {s: (gt["size"] == s).to_numpy() for s in SIZES[:3]}
        groups |= {"<32 px": small["<16"] | small["16-32"]}
        groups |= {f"{n} birds/tile": m for n, m in
                   {"1": density == 1, "2-10": (density > 1) & (density <= 10), ">10": density > 10}.items()}
        groups |= {f"{s} px, >10 birds/tile": m & (density > 10) for s, m in small.items()}
    groups = {g: m for g, m in groups.items() if m.any()}
    rng = np.random.default_rng(seed)
    boots = [np.bincount(rng.integers(0, len(images), len(images)), minlength=len(images)) for _ in range(n_boot)]
    rows = []
    empty = empty_tiles() if set_name == "VALIDATION" else set()
    for thr in (0.3, 0.4):
        scored = {k: Scored(pd.read_csv(p), gt, thr, images) for k, p in models.items()}
        ref = next(iter(scored))
        ones = np.ones(len(images))
        point = {k: s.hits(target, ones) for k, s in scored.items()}
        boot = {k: [s.hits(target, w) for w in boots] for k, s in scored.items()}
        for k, s in scored.items():
            row = {"set": set_name, "iou": thr, "precision": target, "model": k,
                   "threshold": round(float(s.threshold(target, ones)), 3)}
            for g, mask in groups.items():
                r = point[k][mask].mean() * 100
                row[g] = f"{r:.1f}"
                if k != ref and n_boot:
                    d = [((h[mask] * w[gimg][mask]).sum() - (hr[mask] * w[gimg][mask]).sum()) / max((w[gimg][mask]).sum(), 1) * 100
                         for h, hr, w in zip(boot[k], boot[ref], boots)]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    row[g] += f" ({r - point[ref][mask].mean() * 100:+.1f} [{lo:+.1f},{hi:+.1f}])"
            if empty:  # precision above only counts tiles with birds
                p = pd.read_csv(models[k])
                fp = p[p.image_path.isin(empty) & (p.score >= row["threshold"])]
                row["false boxes per 1000 empty tiles"] = f"{1000 * len(fp) / len(empty):.1f}"
            rows.append(row)
    n = {"set": set_name, "model": "n GT", **{g: str(int(m.sum())) for g, m in groups.items()}}
    return pd.concat([pd.DataFrame([n]), pd.DataFrame(rows)], ignore_index=True)


def parse(pairs):
    return dict(p.split("=", 1) for p in pairs or [])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zs", nargs="+", help="label=threshold_sweep *_labelled_boxes.csv; first is the reference")
    ap.add_argument("--val", nargs="+", help="label=eval_detection_checkpoint *_predictions.csv; first is the reference")
    ap.add_argument("--zs-precision", type=float, default=0.854, help="production gate (c6ecec12 @0.70)")
    ap.add_argument("--val-precision", type=float, nargs="+", default=[0.95, 0.97])
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", required=True, help="output stem: <out>.csv and <out>.txt")
    args = ap.parse_args()
    tables = []
    if args.zs:
        tables.append(evaluate(parse(args.zs), zero_shot_gt(), args.zs_precision, "ZERO-SHOT", args.n_boot))
    for P in args.val_precision if args.val else []:
        tables.append(evaluate(parse(args.val), validation_gt(), P, "VALIDATION", args.n_boot))
    df = pd.concat(tables, ignore_index=True)
    df.to_csv(f"{args.out}.csv", index=False)
    with open(f"{args.out}.txt", "w") as f:
        for (s, i, p), t in df[df.model != "n GT"].groupby(["set", "iou", "precision"], sort=False):
            n = df[(df.set == s) & (df.model == "n GT")].dropna(axis=1)
            block = pd.concat([n, t]).dropna(axis=1, how="all").drop(columns=["set", "iou", "precision"], errors="ignore")
            f.write(f"\n=== {s}  IoU {i}  recall % at precision {p}  (diff vs {t.model.iloc[0]} [95% frame bootstrap]) ===\n")
            f.write(block.set_index("model").T.to_string() + "\n")
    print(open(f"{args.out}.txt").read())
