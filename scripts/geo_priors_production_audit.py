"""How often does production predict a species outside its GBIF range for the flight's sub-region?

Reads each flight's imagery/<flight>/.prediction_cache/pool_predictions.csv (flat classifier
`cropmodel_label`), joins the frame index for sub-region, and flags predictions whose class has
fewer than N GBIF records in that sub-region (N=20, and a stricter 1% of its own range total).
"""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/blue/ewhite/b.weinstein/BOEM/geo_priors")
index = pd.read_csv(D / "frame_index.csv", usecols=["basename", "subregion", "region"]).set_index("basename")
gbif = pd.read_csv(D / "gbif_counts.csv")
tot = gbif[gbif.label != "__effort__"].groupby(["label", "subregion"]).n.sum().unstack(fill_value=0)

parts = []
for p in sorted(Path("/blue/ewhite/b.weinstein/BOEM/imagery").glob("*/.prediction_cache/pool_predictions.csv")):
    df = pd.read_csv(p, usecols=lambda c: c in {"image_path", "score", "cropmodel_label", "cropmodel_score"})
    parts.append(df.assign(flight=p.parents[1].name))
df = pd.concat(parts)
df["basename"] = df.image_path.str.replace(r"\.\w+$", "", regex=True)
df = df.join(index, on="basename")
print(f"{len(df):,} predictions, {df.flight.nunique()} flights; with coordinates: {df.subregion.notna().mean():.1%}")
df = df.dropna(subset=["subregion", "cropmodel_label"])
df = df[df.cropmodel_label.isin(tot.index) & df.subregion.isin(tot.columns)]
df["n_here"] = [tot.at[l, s] for l, s in zip(df.cropmodel_label, df.subregion)]
df["share_here"] = df.n_here / tot.loc[df.cropmodel_label].sum(1).to_numpy().clip(1)
df["oor"] = df.n_here < 20
df["rare"] = df.share_here < 0.01
print(df.groupby(["region", "subregion"]).agg(n=("oor", "size"), flights=("flight", "nunique"),
      oor=("oor", "mean"), rare_lt1pct=("rare", "mean")).round(3).to_string())
print("\ntop out-of-range predictions (<20 GBIF records in sub-region):")
print(df[df.oor].groupby(["subregion", "cropmodel_label"]).agg(n=("oor", "size"), mean_score=("cropmodel_score", "mean")).sort_values("n", ascending=False).head(15).round(2).to_string())
print("\nout-of-range share by classifier confidence:")
print(df.groupby(pd.cut(df.cropmodel_score, [0, .5, .7, .9, 1.0]), observed=True).oor.agg(["size", "mean"]).round(3).to_string())
print("\nflat label for Halichoerus grypus / Phoca vitulina by sub-region:")
print(df[df.cropmodel_label.isin(["Halichoerus grypus", "Phoca vitulina"])].groupby(["cropmodel_label", "subregion"]).size().to_string())
