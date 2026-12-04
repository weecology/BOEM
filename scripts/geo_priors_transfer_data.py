"""Manifest and Gulf crops for the Atlantic -> Gulf transfer experiment (see SPECIES_GEO_PRIORS_PLAN.md, E6).

base : 0139af8c's training and validation crops whose frame is known to be outside the Gulf (coordinates, or the
       NYSERDA survey). Crops with no known location (boemy1/2, unknown) are left out: they could be Gulf.
gulf : every valid human-labelled Gulf box in 0139af8c's classes, cut fresh with the same 30 px buffer.
Gulf days are split into two folds; each fold's test set is the other fold's pool of "new survey" data, so no test
day is ever trained on. `rank` orders each fold's flights (seeded) so that larger fractions contain smaller ones.
Writes geo_priors/transfer/{manifest.csv,gulf_crops/}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from deepforest.model import CropModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classification import map_turtle_labels, preprocess_images  # noqa: E402

ROOT = Path("/blue/ewhite/b.weinstein/BOEM")
D, TILES = ROOT / "geo_priors", ROOT / "training/crops"
OUT = D / "transfer"
CROPS = ROOT / "training/classification/crops"
REF = "0139af8cad264f569519cd06074acd66"
FOLD_A_DAYS = ["20241220", "20250217", "20260710", "20260712"]  # chosen so both folds have similar box counts per coast
classes = (D / "eval_classes_0139af8c.txt").read_text().split("\n")

base = pd.read_csv(D / "e0_crops_0139af8c.csv", low_memory=False)
base = base[(base.lat.notna() & (base.region != "Gulf")) | (base.survey == "nyserda")]
base["path"] = [str(CROPS / s / "buffer_30" / REF / lab / f) for s, lab, f in zip(base.split, base.label, base.filename)]

index = pd.read_csv(D / "frame_index.csv", usecols=["basename", "lat", "lon", "date", "flight", "region", "subregion"], low_memory=False)
index = index[index.region == "Gulf"].set_index("basename")
parts = [pd.read_csv(p, usecols=["image_path", "xmin", "ymin", "xmax", "ymax", "label"]).assign(basename=f)
         for f in index.index if (p := TILES / f"{f}.csv").exists()]
gulf = pd.concat(parts)
gulf["label"] = map_turtle_labels(gulf.label)
gulf = gulf[~gulf.label.astype(str).str.contains("/")]
gulf["label"] = gulf.label.astype(str).str.split().str[:2].str.join(" ")
box = ["xmin", "ymin", "xmax", "ymax"]
gulf = gulf[gulf.label.isin(classes) & (gulf[box] > 0).all(axis=1)].drop_duplicates(["image_path", *box, "label"])
gulf = gulf.join(index, on="basename").reset_index(drop=True)
preprocess_images(CropModel(), gulf, str(TILES), str(OUT / "gulf_crops"), expand_pixels=30)
gulf["path"] = [str(OUT / "gulf_crops" / lab / f"{Path(p).stem}_{i}.png")
                for i, (lab, p) in enumerate(zip(gulf.label, gulf.image_path))]
gulf["fold"] = np.where(gulf.flight.str[:8].isin(FOLD_A_DAYS), "A", "B")
rng = np.random.default_rng(0)
for f in "AB":
    flights = rng.permutation(sorted(gulf[gulf.fold == f].flight.unique()))
    gulf.loc[gulf.fold == f, "rank"] = gulf.flight.map({x: i / len(flights) for i, x in enumerate(flights)})

df = pd.concat([base.assign(split="base_" + base.split), gulf.assign(split="gulf")])
missing = [p for p in df.path if not Path(p).exists()]
assert not missing, missing[:5]
df[["split", "label", "path", "basename", "flight", "lat", "lon", "date", "region", "subregion", "fold", "rank"]].to_csv(OUT / "manifest.csv", index=False)
print(df.groupby("split").agg(n=("label", "size"), classes=("label", "nunique")))
print(gulf.groupby(["fold", "subregion"]).agg(n=("label", "size"), flights=("flight", "nunique"), classes=("label", "nunique")))
print("Gulf classes with no base training crop:", sorted(set(gulf.label) - set(base[base.split == "train"].label)))
