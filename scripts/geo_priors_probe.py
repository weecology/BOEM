"""Where would the location prior stop the classifier naming a magnificent frigatebird?

Takes held-out frigatebird crops, keeps their image logits fixed, and moves them over a lat/lon grid in July and January.
Encoders are trained WITHOUT any flight that saw a frigatebird, so the Gulf is a new place for this species.
  adjusted = logit + lam * w(location) * log presence
Prior variants: coast-heavy GBIF+BOEM; the same with 1 degree blur; + open-Gulf ship-survey records as a third, equally
weighted source; and that last one gated by survey effort, w = v / (v + 20), where v = survey visits (distinct 0.1 degree
cell x day with any record or any BOEM frame) within 100 km. w goes to 0 where nobody has looked, leaving the image alone.
lam = 1 is the weight tuned in E4; lam = T = 4.47 counts a calibrated image probability and the prior equally.

Usage: python scripts/geo_priors_probe.py     Writes geo_priors/probe/.
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.neighbors import BallTree

import geo_priors_sinr as G

OUT = G.D / "probe"
OUT.mkdir(exist_ok=True)
SP, T = "Fregata magnificens", 4.4675
K = G.cidx[SP]
LAMS = [1.0, T, 10.0, 20.0]
DAYS = {"July": 194, "January": 15}
LAT, LON = np.arange(24.1, 31, 0.2), np.arange(-98, -79.9, 0.2)
glat, glon = (a.ravel() for a in np.meshgrid(LAT, LON, indexing="ij"))
classes = np.array(G.classes)

boxes = pd.read_csv(G.D / "eval_boxes_0139af8c.csv")
is_sp = (boxes.label == SP).to_numpy()
birds, logits = boxes[is_sp].reset_index(drop=True), np.load(G.D / "eval_logits_0139af8c.npy")[is_sp]
birds["image_only"] = classes[logits.argmax(1)]
birds["margin"] = logits[:, K] - np.delete(logits, K, 1).max(1)
right = (birds.image_only == SP).to_numpy()
print(birds[["basename", "lat", "lon", "image_only", "margin"]].to_string())

boem, gbif, off = G.load_boem(), G.load_gbif(), G.load_offshore()
crops = pd.read_csv(G.D / "e0_crops_0139af8c.csv", low_memory=False).dropna(subset=["lat"])
crops = crops[crops.label.isin(G.cidx)].drop_duplicates(["basename", "label"])
assert len(crops) == len(boem)
no_frig = boem[~crops.flight.isin(set(crops[crops.label == SP].flight) | set(birds.flight)).to_numpy()]
VARIANTS = {"GBIF + BOEM": ([no_frig, gbif], 0.0), "GBIF + BOEM, 1° blur": ([no_frig, gbif], 1.0),
            "+ open-Gulf ship surveys": ([no_frig, gbif, off], 0.0)}

idx = pd.read_csv(G.D / "frame_index.csv", usecols=["lat", "lon", "date"], low_memory=False)
raw = [pd.read_csv(G.D / f, usecols=["lat", "lon", "date"]) for f in ("gbif_points.csv", "gbif_offshore_gulf.csv")]
eff = pd.concat([idx, *raw])
eff = eff[eff.lat.between(22, 33) & eff.lon.between(-100, -78)]
visits = pd.DataFrame({"a": eff.lat.round(1), "o": eff.lon.round(1), "d": eff.date.astype(str).str[:10]}).drop_duplicates()
tree = BallTree(np.radians(visits[["a", "o"]].to_numpy(float)), metric="haversine")
v = tree.query_radius(np.radians(np.c_[glat, glon]), 100 / 6371, count_only=True)
gate = v / (v + 20)

prior = {}
for name, (parts, jitter) in VARIANTS.items():
    print("training", name, flush=True)
    m = G.train(pd.concat(parts), jitter=jitter)
    torch.save(m.state_dict(), OUT / f"{len(prior)}.pt")
    for mon, d in DAYS.items():
        prior[name, mon] = G.log_presence(m, glat, glon, np.full(glat.size, d))
for mon in DAYS:
    prior["+ ship surveys, effort gate", mon] = prior["+ open-Gulf ship surveys", mon] * gate[:, None]
names = list(dict.fromkeys(n for n, _ in prior))

world = gpd.read_file(G.D / "ne" / "ne_50m_coastline.shp").cx[LON[0]:LON[-1], LAT[0]:LAT[-1]]
open_gulf = ((glat > 25) & (glat < 27.3) & (glon > -96) & (glon < -84.5))
rows, kept = [], {}
for (name, mon), lp in prior.items():
    for lam in LAMS:
        pred = (logits[right][:, None, :] + lam * lp[None]).argmax(2)
        kept[name, mon, lam] = (pred == K).mean(0)
        swaps = pd.Series(classes[pred[:, open_gulf][pred[:, open_gulf] != K]]).value_counts()
        rows.append({"prior": name, "month": mon, "lam": round(lam, 2), "open_gulf_kept": (pred[:, open_gulf] == K).mean(),
                     "anywhere_kept": (pred == K).mean(), "presence_open_gulf_median": np.exp(np.median(lp[open_gulf, K])),
                     "main_replacement": swaps.index[0] if len(swaps) else ""})
res = pd.DataFrame(rows)
res.to_csv(OUT / "probe_summary.csv", index=False)
print(res.round(3).to_string())
np.savez(OUT / "probe_grid.npz", lat=glat, lon=glon, visits=v, gate=gate, names=np.array(names),
         **{f"{names.index(n)}_{mon}": lp for (n, mon), lp in prior.items()})

for mon in DAYS:
    fig, axes = plt.subplots(len(names), 1 + len(LAMS), figsize=(3.6 * (1 + len(LAMS)), 1.75 * len(names)), squeeze=False)
    for r, name in enumerate(names):
        cols = [("presence", np.exp(prior[name, mon][:, K]), "magma")] + [(f"λ = {lam:.3g}", kept[name, mon, lam], "RdYlBu") for lam in LAMS]
        for ax, (title, z, cmap) in zip(axes[r], cols):
            im = ax.pcolormesh(LON, LAT, z.reshape(len(LAT), len(LON)), cmap=cmap, vmin=0, vmax=1, shading="auto")
            world.plot(ax=ax, color="w" if cmap == "magma" else "k", lw=0.5)
            ax.set(xlim=(LON[0], LON[-1]), ylim=(LAT[0], LAT[-1]), xticks=[], yticks=[])
            if r == 0:
                ax.set_title("encoder presence" if title == "presence" else f"still named, {title}", fontsize=9)
        axes[r, 0].set_ylabel(name, fontsize=8)
        axes[r, 0].scatter(birds.lon, birds.lat, s=6, c="cyan")
    fig.colorbar(im, ax=axes, shrink=0.5, label=f"share of {right.sum()} frigatebird images still named frigatebird")
    fig.savefig(OUT / f"probe_{mon}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

fig, axes = plt.subplots(1, len(birds), figsize=(2 * len(birds), 2.4))
for ax, b in zip(axes, birds.itertuples()):
    img = Image.open(G.D.parent / "training/crops" / b.image_path).convert("RGB")
    ax.imshow(img.crop((b.xmin - 30, b.ymin - 30, b.xmax + 30, b.ymax + 30)))
    ax.set_title(f"{b.image_only}\nmargin {b.margin:.1f}", fontsize=7)
    ax.axis("off")
fig.savefig(OUT / "birds.png", dpi=150, bbox_inches="tight")
