"""Report figure and per-bird numbers for the frigatebird probe, from geo_priors/probe/probe_grid.npz (no retraining)."""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geo_priors_sinr as G

OUT, SP = G.D / "probe", "Fregata magnificens"
K, C, LAMS = G.cidx[SP], np.array(G.classes), [1.0, 4.4675, 10.0]
z = np.load(OUT / "probe_grid.npz")
lat, lon, names = z["lat"], z["lon"], list(z["names"])
A, O = np.unique(lat), np.unique(lon)
boxes = pd.read_csv(G.D / "eval_boxes_0139af8c.csv")
s = (boxes.label == SP).to_numpy()
birds, logits = boxes[s].reset_index(drop=True), np.load(G.D / "eval_logits_0139af8c.npy")[s]
right = logits.argmax(1) == K

rows = []
for i, name in enumerate(names):
    lp = z[f"{i}_July"]
    for b in range(len(birds)):
        cell = np.hypot(lat - birds.lat[b], lon - birds.lon[b]).argmin()
        rows.append({"prior": name, "bird": b, "presence": np.exp(lp[cell, K]), "image_only": C[logits[b].argmax()],
                     **{f"lam{w:.3g}": C[(logits[b] + w * lp[cell]).argmax()] for w in LAMS}})
res = pd.DataFrame(rows)
res.to_csv(OUT / "probe_true_locations.csv", index=False)
print(res.round(3).to_string())

coast = gpd.read_file(G.D / "ne" / "ne_50m_coastline.shp").cx[O[0]:O[-1], A[0]:A[-1]]
fig, axes = plt.subplots(len(names), 1 + len(LAMS), figsize=(14, 6.8), layout="constrained")
for r, name in enumerate(names):
    lp = z[f"{r}_July"]
    cols = [("Frigatebird presence (encoder)", np.exp(lp[:, K]), "magma")]
    cols += [(f"Prior strength λ = {w:.3g}", ((logits[right][:, None] + w * lp[None]).argmax(2) == K).mean(0), "RdYlBu") for w in LAMS]
    for ax, (title, v, cmap) in zip(axes[r], cols):
        im = ax.pcolormesh(O, A, v.reshape(len(A), len(O)), cmap=cmap, vmin=0, vmax=1, shading="auto")
        coast.plot(ax=ax, color="w" if cmap == "magma" else "k", lw=0.6)
        ax.scatter(birds.lon, birds.lat, s=10, c="cyan", edgecolor="k", lw=0.4)
        ax.set(xlim=(O[0], O[-1]), ylim=(A[0], A[-1]), xticks=[], yticks=[], aspect=1.12)
        if r == 0:
            ax.set_title(title, fontsize=10)
    axes[r, 0].set_ylabel(name.replace(", ", ",\n").replace("ship surveys", "\nship surveys", 1), fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.6, label=f"Share of {right.sum()} images still named frigatebird")
fig.suptitle("Moving four held-out frigatebird images around the Gulf in July (dots: where the six birds were photographed)", fontsize=11)
fig.savefig(OUT / "probe_figure.png", dpi=170)
