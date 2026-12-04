"""Score and plot the Atlantic -> Gulf transfer experiment: Gulf accuracy vs share of Gulf flights used for training.

Every Gulf box is scored once per x value, by a model that never trained on its day (2 day-folds, pooled).
Two lines: the image classifier alone, and the same classifier plus the GBIF + BOEM location prior. The prior's weight is
tuned on non-Gulf validation crops only. Intervals are a bootstrap over test flights; the gain is paired.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geo_priors_sinr as G
from geo_priors_transfer_train import OUT, RUNS

LAMS = [0, 0.25, 0.5, 1, 2, 4, 8, 16]
B = 1000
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
    flights = [g for _, g in d.groupby("flight")]
    for metric, f, sub in (("box", box, d), ("macro", macro, d[d.label.isin(common)])):
        by = {k: g[g.label.isin(common)] if metric == "macro" else g for k, g in enumerate(flights)}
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

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (metric, title) in zip(axes, [("box", "All Gulf boxes"), ("macro", f"Average over {len(common)} species with ≥10 boxes")]):
    d = res[(res.variant == "gbif_off") & (res.metric == metric)].sort_values("pct")
    for col, color, name in [("image", "#555555", "Image classifier"), ("prior", "#1f77b4", "Image classifier + GBIF/BOEM location prior")]:
        ax.plot(d.pct, 100 * d[col], "o-", color=color, label=name)
        ax.fill_between(d.pct, 100 * d[f"{col}_lo"], 100 * d[f"{col}_hi"], color=color, alpha=0.12, lw=0)
    ax.set(xlabel="Gulf flights used for training (% of the available half)", ylabel="Accuracy on held-out Gulf days (%)", title=title)
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "transfer_curve.png", dpi=170)
