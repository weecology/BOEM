"""Coarse binary range mask as a prior: a class is "in range" in a grid cell x season if BOEM+GBIF have at least
`k` records there or in the 8 neighbouring cells; out-of-range cells get log(eps), in-range cells get 0.

adjusted logit = logit + log(eps) * [out of range]. Cell size, k and eps are swept; settings are tuned on one
flight half and scored on the other, and BOEM records from the scored half's flights are excluded from its mask.
Seasons are 3-month windows centred on each month (circular), so December borrows from January.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter

import geo_priors_sinr as G

OUT = G.D / "sinr" / "range_mask"
OUT.mkdir(parents=True, exist_ok=True)
pts = pd.concat([G.load_boem(), G.load_gbif()])
pts["month"] = pd.to_datetime(pts.doy - 1, unit="D", origin="2001-01-01").dt.month
boxes = pd.read_csv(G.D / "eval_boxes_0139af8c.csv")
logits = np.load(G.D / "eval_logits_0139af8c.npy")
valid = (boxes[["xmin", "ymin", "xmax", "ymax"]] != 0).all(axis=1).to_numpy()
boxes, logits = boxes[valid].reset_index(drop=True), logits[valid]
y = boxes.label.map(G.cidx).to_numpy()
fold = G.fold_of(boxes.flight.fillna(boxes.basename))
bmonth = pd.to_datetime(boxes.date).dt.month.to_numpy()


def in_range(p: pd.DataFrame, cell: float, k: int) -> np.ndarray:
    """[class, month, lat cell, lon cell] boolean."""
    ny, nx = int(np.ceil(np.ptp(G.LAT) / cell)), int(np.ceil(np.ptp(G.LON) / cell))
    iy = ((p.lat - G.LAT[0]) // cell).clip(0, ny - 1).astype(int)
    ix = ((p.lon - G.LON[0]) // cell).clip(0, nx - 1).astype(int)
    n = np.zeros((len(G.classes), 12, ny, nx))
    np.add.at(n, (p.label.map(G.cidx).to_numpy(), p.month.to_numpy() - 1, iy, ix), 1)
    n = n + np.roll(n, 1, 1) + np.roll(n, -1, 1)  # +-1 month
    n = n + sum(np.roll(np.roll(n, dy, 2), dx, 3) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    return n >= k


def metrics(z, mask):
    pred, yy = z[mask].argmax(1), y[mask]
    return (pred == yy).mean(), pd.Series(pred == yy).groupby(yy).mean().mean()


rows, masks = [], {}
for cell, k in itertools.product([0.5, 1.0, 2.0, 5.0], [1, 3, 10]):
    out = np.zeros_like(logits, bool)
    for f in (0, 1):
        m = in_range(pts[pts.fold != f], cell, k)
        sel = fold == f
        iy = ((boxes.lat[sel] - G.LAT[0]) // cell).clip(0, m.shape[2] - 1).astype(int).to_numpy()
        ix = ((boxes.lon[sel] - G.LON[0]) // cell).clip(0, m.shape[3] - 1).astype(int).to_numpy()
        out[sel] = ~m[:, bmonth[sel] - 1, iy, ix].T
    masks[(cell, k)] = out
    for eps, f in itertools.product([1e-4, 1e-3, 1e-2, 0.05, 0.2], (0, 1)):
        z = logits + np.log(eps) * out
        rows.append({"cell": cell, "k": k, "eps": eps, "fold": f, "out_frac": out[fold == f].mean(),
                     "true_out": out[np.arange(len(y)), y][fold == f].mean(),
                     **dict(zip(["box_acc", "macro_acc"], metrics(z, fold == f)))})
res = pd.DataFrame(rows)
res.to_csv(OUT / "sweep.csv", index=False)

lines = []
for f in (0, 1):
    b = res[res.fold == 1 - f].sort_values("macro_acc").iloc[-1]
    t = res[(res.fold == f) & (res.cell == b.cell) & (res.k == b.k) & (res.eps == b.eps)].iloc[0]
    base = metrics(logits, fold == f)
    lines.append(f"fold {f}: cell={b.cell} k={b.k} eps={b.eps} (tuned on other half) box {base[0]:.4f}->{t.box_acc:.4f} "
                 f"macro {base[1]:.4f}->{t.macro_acc:.4f}; true label masked out {t.true_out:.2%}")
lines.append("\nper cell size, best k/eps on the full sample (mean of folds):")
g = res.groupby(["cell", "k", "eps"])[["box_acc", "macro_acc", "true_out"]].mean()
lines.append(g.loc[g.groupby(level="cell").macro_acc.idxmax()].round(4).to_string())
(OUT / "report.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
