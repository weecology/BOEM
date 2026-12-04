"""Score and plot the Atlantic -> Gulf transfer experiment: Gulf accuracy vs share of Gulf flights used for training.

Every Gulf box is scored once per x value, by a model that never trained on its day (2 day-folds, pooled).
Two lines: the image classifier alone, and the same classifier plus the GBIF + BOEM location prior. The prior's weight is
tuned on non-Gulf validation crops only. One flight of dim, sitting herring gulls holds a third of all Gulf boxes, so box
accuracy is also reported without it. Both prior variants are plotted. Decided 2026-12-04, with only the 0% and 100% runs finished. Intervals are a bootstrap over test flights; the gain is paired.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geo_priors_sinr as G
from geo_priors_transfer_train import OUT, RUNS

LAMS = [0, 0.25, 0.5, 1, 2, 4, 8, 16]
B = 1000
GULL_FLIGHT = "20241220_104800"
val_rows = pd.read_csv(OUT / "priors/val_rows.csv")


def load(pool: str, pct: int, variant: str) -> tuple[pd.DataFrame, float]:
    run = OUT / "runs" / f"{pool}{pct}"
    z = np.load(run / "logits.npz")
    cols = [G.cidx[c] for c in z["classes"]]
    test, val = pd.read_csv(run / "test.csv"), pd.read_csv(run / "val.csv")
    lv = pd.DataFrame(z["val"], index=val.path).loc[val_rows.path].to_numpy()
    pv = np.load(OUT / "priors" / f"val_{variant}.npy")[:, cols]
    macro = {lam: pd.Series(z["classes"][(lv + lam * pv).argmax(1)] == val_rows.label).groupby(val_rows.label).mean().mean() for lam in LAMS}
    lam = max(macro, key=macro.get)
    pt = np.load(OUT / "priors" / f"{pool}{pct}_{variant}.npy")[:, cols]
    hit = lambda w: z["classes"][(z["test"] + w * pt).argmax(1)] == test.label.to_numpy()
    sweep = {f"lam{w:g}": hit(w) for w in LAMS}
    return test[["label", "flight", "subregion"]].assign(variant=variant, pct=pct, image=hit(0), prior=hit(lam), lam=lam, **sweep), lam


box = lambda d, c: d[c].mean()
macro = lambda d, c: d.groupby("label")[c].mean().mean()
rng = np.random.default_rng(0)
parts, rows = [], []
for variant in ("gbif", "gbif_off"):
    for pool, pct in RUNS:
        parts.append(load(pool, pct, variant)[0])
full = pd.concat(parts, ignore_index=True)
full.to_csv(OUT / "per_box.csv", index=False)
n_class = full[(full.pct == 0) & (full.variant == "gbif")].label.value_counts()
common = n_class.index[n_class >= 10]  # macro over classes with at least 10 Gulf boxes
for (variant, pct), d in full.groupby(["variant", "pct"]):
    subsets = {"box": d, "box_no_gull_flight": d[d.flight != GULL_FLIGHT], "macro": d[d.label.isin(common)]}
    for metric, sub in subsets.items():
        f = macro if metric == "macro" else box
        by = dict(enumerate(g for _, g in sub.groupby("flight")))
        boot = [pd.concat([by[i] for i in rng.integers(len(by), size=len(by))]) for _ in range(B)]
        im, pr = (np.array([f(s, c) for s in boot]) for c in ("image", "prior"))
        q = lambda x: np.percentile(x, [2.5, 97.5])
        rows.append({"variant": variant, "pct": pct, "metric": metric, "n": len(sub), "lam": sorted(d.lam.unique()),
                     "image": f(sub, "image"), "image_lo": q(im)[0], "image_hi": q(im)[1],
                     "prior": f(sub, "prior"), "prior_lo": q(pr)[0], "prior_hi": q(pr)[1],
                     "gain": f(sub, "prior") - f(sub, "image"), "gain_lo": q(pr - im)[0], "gain_hi": q(pr - im)[1],
                     **{f"lam{w:g}": f(sub, f"lam{w:g}") for w in LAMS}})
res = pd.DataFrame(rows)
res.to_csv(OUT / "transfer_summary.csv", index=False)
print(res.round(3).to_string())

titles = {"box": "All Gulf boxes", "box_no_gull_flight": "Without the one gull-heavy flight",
          "macro": f"Average over {len(common)} species with ≥10 boxes"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for ax, (metric, title) in zip(axes, titles.items()):
    d = res[res.metric == metric].sort_values("pct")
    for variant, col, color, style, name in [
            ("gbif", "image", "#555555", "o-", "Image classifier"),
            ("gbif", "prior", "#1f77b4", "o-", "+ location prior (GBIF + BOEM)"),
            ("gbif_off", "prior", "#1f77b4", "s--", "+ location prior, with open-Gulf ship surveys")]:
        x = d[d.variant == variant]
        ax.plot(x.pct, 100 * x[col], style, color=color, label=name)
        if style == "o-":
            ax.fill_between(x.pct, 100 * x[f"{col}_lo"], 100 * x[f"{col}_hi"], color=color, alpha=0.12, lw=0)
    ax.set(xlabel="Gulf flights used for training\n(% of the available half)", title=title, ylim=(0, None))
axes[0].set_ylabel("Accuracy on held-out Gulf days (%)")
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "transfer_curve.png", dpi=170)
