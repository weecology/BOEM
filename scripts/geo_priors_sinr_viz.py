"""Figures for the SINR location encoders (geo_priors_sinr.py): species embeddings, range maps, location embedding.

Usage: python geo_priors_sinr_viz.py boem gbif boem_gbif   (any arms that have sinr_full.pt)
Writes PNGs to geo_priors/sinr/figures/<arm1>_vs_<arm2>.../.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ARMS = sys.argv[1:]
import geo_priors_sinr as G

FIG = G.D / "sinr" / "figures" / "_vs_".join(ARMS)
FIG.mkdir(parents=True, exist_ok=True)
coast = gpd.read_file(G.D / "ne" / "ne_50m_coastline.shp").cx[G.LON[0]:G.LON[1], G.LAT[0]:G.LAT[1]]

GROUPS = {
    "Loons/grebes": ["Gavia", "Podiceps"], "Sea ducks": ["Somateria", "Melanitta", "Clangula", "Bucephala", "Mergus"],
    "Other waterfowl": ["Anas", "Branta", "Chen"], "Gulls": ["Larus", "Leucophaeus", "Chroicocephalus", "Rissa"],
    "Terns/skimmer": ["Sterna", "Sternula", "Thalasseus", "Hydroprogne", "Chlidonias", "Rynchops"],
    "Alcids": ["Alca", "Alle", "Uria", "Cepphus", "Fratercula"],
    "Tubenoses": ["Calonectris", "Fulmarus", "Oceanites", "Oceanodroma", "Pterodroma", "Puffinus"],
    "Gannet/pelican/cormorant/frigate": ["Morus", "Pelecanus", "Phalacrocorax", "Fregata"],
    "Shorebirds": ["Arenaria", "Calidris", "Phalaropus", "Pluvialis"],
    "Waders/other birds": ["Ardea", "Eudocimus", "Haliaeetus", "Columba"],
    "Marine mammals": ["Balaenoptera", "Megaptera", "Delphinus", "Stenella", "Tursiops", "Halichoerus", "Phoca"],
    "Turtles/fish": ["Chelonioidea", "Mola"],
}
group_of = {g: grp for grp, genera in GROUPS.items() for g in genera}
groups = [group_of[c.split()[0]] for c in G.classes]
palette = dict(zip(GROUPS, plt.cm.tab20.colors[::2] + plt.cm.tab20.colors[1::2]))
MAP_SPECIES = ["Halichoerus grypus", "Somateria mollissima", "Morus bassanus", "Thalasseus maximus", "Pelecanus occidentalis",
               "Melanitta perspicillata", "Gavia immer", "Larus argentatus", "Fregata magnificens"]
MONTHS = {"Jan": 15, "Apr": 105, "Jul": 196, "Oct": 288}


def load(arm: str) -> G.SINR:
    m = G.SINR()
    m.load_state_dict(torch.load(G.D / "sinr" / arm / "sinr_full.pt"))
    return m.eval()


def grid(step: float = 0.2):
    lon, lat = np.meshgrid(np.arange(*G.LON, step), np.arange(*G.LAT, step))
    return lat, lon


def embedding_plots(arm: str, model: G.SINR):
    W = model.head.weight.detach().numpy()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    for ax, (name, xy) in zip(axes, [("PCA", PCA(2).fit_transform(Wn)),
                                     ("t-SNE", TSNE(2, perplexity=12, init="pca", random_state=0).fit_transform(Wn))]):
        for grp in GROUPS:
            s = np.array(groups) == grp
            ax.scatter(*xy[s].T, c=[palette[grp]], s=60, label=grp, edgecolor="k", lw=0.4)
        for (px, py), c in zip(xy, G.classes):
            ax.annotate(c, (px, py), fontsize=7, xytext=(3, 2), textcoords="offset points")
        ax.set_title(f"{name} of species embeddings ({arm})")
    axes[0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / f"species_embedding_{arm}.png", dpi=110)
    plt.close(fig)

    sim = Wn @ Wn.T
    order = leaves_list(linkage(Wn, "average", metric="cosine"))
    fig, ax = plt.subplots(figsize=(16, 15))
    ax.imshow(sim[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [G.classes[i] for i in order]
    ax.set_xticks(range(len(order)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), labels, fontsize=7)
    for t, i in zip(ax.get_yticklabels(), order):
        t.set_color(palette[groups[i]])
    ax.set_title(f"Cosine similarity of species embeddings, clustered ({arm})")
    fig.tight_layout()
    fig.savefig(FIG / f"species_similarity_{arm}.png", dpi=110)
    plt.close(fig)


def range_maps(models: dict):
    lat, lon = grid()
    boem = G.load_boem()
    for sp in MAP_SPECIES:
        fig, axes = plt.subplots(len(models), len(MONTHS), figsize=(4.2 * len(MONTHS), 3.0 * len(models)), squeeze=False)
        pts = boem[boem.label == sp]
        for r, (arm, m) in enumerate(models.items()):
            for c, (mon, d) in enumerate(MONTHS.items()):
                p = np.exp(G.log_presence(m, lat.ravel(), lon.ravel(), np.full(lat.size, d))[:, G.cidx[sp]])
                ax = axes[r, c]
                ax.pcolormesh(lon, lat, p.reshape(lat.shape), cmap="magma", vmin=0, vmax=1, shading="auto")
                coast.plot(ax=ax, color="w", lw=0.4)
                near = pts[(np.abs(pts.doy - d) < 45) | (np.abs(pts.doy - d) > 320)]
                ax.scatter(near.lon, near.lat, s=3, c="cyan", alpha=0.6)
                ax.set(xlim=G.LON, ylim=G.LAT, xticks=[], yticks=[])
                ax.set_title(f"{arm} | {mon}", fontsize=9)
        fig.suptitle(f"{sp}: encoder presence (colour, 0-1); BOEM training crops within 45 days (cyan)")
        fig.tight_layout()
        fig.savefig(FIG / f"range_{sp.replace(' ', '_')}.png", dpi=100)
        plt.close(fig)


def location_embedding(models: dict):
    lat, lon = grid(0.15)
    fig, axes = plt.subplots(len(models), 2, figsize=(11, 3.6 * len(models)), squeeze=False)
    for r, (arm, m) in enumerate(models.items()):
        for c, (mon, d) in enumerate([("Jan", 15), ("Jul", 196)]):
            with torch.no_grad():
                e = m.encoder(G.features(lat.ravel(), lon.ravel(), np.full(lat.size, d))).numpy()
            rgb = PCA(3).fit_transform(e)
            rgb = (rgb - rgb.min(0)) / np.ptp(rgb, 0)
            ax = axes[r, c]
            ax.imshow(rgb.reshape(*lat.shape, 3), origin="lower", extent=[*G.LON, *G.LAT], aspect="auto")
            coast.plot(ax=ax, color="k", lw=0.4)
            ax.set(xlim=G.LON, ylim=G.LAT, xticks=[], yticks=[], title=f"{arm} | {mon}: location embedding, PCA->RGB")
    fig.tight_layout()
    fig.savefig(FIG / "location_embedding.png", dpi=110)
    plt.close(fig)


models = {arm: load(arm) for arm in ARMS}
for arm, m in models.items():
    embedding_plots(arm, m)
range_maps(models)
location_embedding(models)
print("figures in", FIG)
