"""E8: one table of Atlantic, Gulf and Arctic crops with location and date, and every split, fixed before any training.

Crops: the E6 manifest (0139af8c's non-Gulf training pool, and every valid human-labelled Gulf box) plus all human Arctic
boxes. New York Bight frames have a date but no coordinates, so they get the middle of the survey area.
Writes to geo_transfer/: crops.npy (n x 224 x 224 x 3, uint8), manifest.csv (one row per crop, same order), classes.txt.

Columns that define the experiments:
  known     False: label above species or outside classes.txt, or a repeated crop. Never trained on or scored as a species.
  fold      0-2, by survey day over all regions: E9 trains on two folds and tests on the third. Arctic: "train" for its
            training flights and "test" for its holdout flights, in every fold.
  inner     day used to tune the prior's weight; never trained on in E9 or in the E10 source models. Atlantic only.
  target    E10 held-out target: midatlantic, winter (northern Atlantic, January-February), gulf, arctic
  half      A/B, by survey day within a target: adapt on flights of one half, test on the other
"""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from deepforest.model import CropModel
from PIL import Image
from torchvision.transforms.functional import resize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.project_finetune import boxes_of, labels  # noqa: E402
from src.label_studio import load_project_config  # noqa: E402

ROOT = Path("/blue/ewhite/b.weinstein/BOEM")
OUT = ROOT / "geo_transfer"
XY = ["xmin", "ymin", "xmax", "ymax"]
NY_BIGHT = (40.0, -72.6)  # approximate middle of the NYSERDA survey area
EXPAND, MIN_NEW, MAX_INNER_DAY = 30, 5, 1000
Image.MAX_IMAGE_PIXELS = None


def shrink(image: Image.Image) -> np.ndarray:
    """CropModel's own resize (antialiased bilinear on a float tensor), stored as uint8."""
    x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float()
    return resize(x, [224, 224], antialias=True).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()


def read_crop(path: str) -> np.ndarray:
    torch.set_num_threads(1)
    return shrink(Image.open(path))


def arctic_crops() -> tuple[pd.DataFrame, np.ndarray]:
    cfg = load_project_config("arctic")
    held_out = list(cfg.project.holdout_flights)
    test, train = labels(cfg, "validation"), labels(cfg, "train", "review")
    train = train[~train.flight.isin(held_out) & ~train.image_path.isin(test.image_path)]
    df = pd.concat([boxes_of(train).assign(fold="train"), boxes_of(test).assign(fold="test")], ignore_index=True)
    df["basename"] = df.image_path.map(lambda p: Path(p).stem)
    captures = pd.concat(pd.read_csv(f, usecols=["Basename", "Lat", "Lon", "Date"])
                         for f in (ROOT / "arctic/metadata").glob("*_captures.csv")).drop_duplicates("Basename")
    df = df.merge(captures.rename(columns={"Basename": "basename", "Lat": "lat", "Lon": "lon", "Date": "date"}), on="basename", how="left")
    assert df.lat.notna().all()
    square, crops = CropModel().expand_bbox_to_square, {}
    for frame, g in df.groupby("frame"):
        with Image.open(frame) as im:
            im = im.convert("RGB")
            for i, (x0, y0, x1, y1) in zip(g.index, g[XY].to_numpy(float)):
                box = [max(0, x0 - EXPAND), max(0, y0 - EXPAND), min(im.width, x1 + EXPAND), min(im.height, y1 + EXPAND)]
                crops[i] = shrink(im.crop([int(v) for v in square(box, *im.size)]))
    df["path"] = [f"{f}#{i}" for f, i in zip(df.frame, df.index)]
    return df.assign(subregion="Arctic", region="Arctic"), np.stack([crops[i] for i in df.index])


def split_days(df: pd.DataFrame, k: int, tries: int = 3000, seed: int = 0) -> dict[str, int]:
    """Day -> fold. Of `tries` random assignments, the one that lets the most species x region cells be tested on a day
    the species was not trained on (>= 5 boxes in the other folds), with folds of similar size in every region."""
    counts = df.groupby(["subregion", "label", "day"]).size().rename("n").reset_index()
    days = np.array(sorted(df.day.unique()))
    at = counts.day.map({d: i for i, d in enumerate(days)}).to_numpy()
    cell = counts.groupby(["subregion", "label"]).ngroup().to_numpy()
    species, region = counts.label.astype("category").cat.codes.to_numpy().astype(int), counts.subregion.astype("category").cat.codes.to_numpy().astype(int)
    n, rng, best = counts.n.to_numpy(), np.random.default_rng(seed), (-np.inf, None)
    for _ in range(tries):
        fold = rng.integers(k, size=len(days))
        tab = lambda key: np.stack([np.bincount(key[fold[at] == f], n[fold[at] == f], key.max() + 1) for f in range(k)])
        in_cell, in_species, in_region = tab(cell), tab(species), tab(region)
        trainable = (in_species.sum(0) - in_species) >= 5
        cell_species = np.zeros(cell.max() + 1, int)
        cell_species[cell] = species
        tested = ((in_cell > 0) & trainable[:, cell_species]).sum() / in_cell.shape[1] / k
        uneven = np.abs(in_region / in_region.sum(0) - 1 / k).mean()
        if tested - uneven > best[0]:
            best = (tested - uneven, fold)
    return dict(zip(days, best[1]))


def main() -> None:
    e6 = pd.read_csv(ROOT / "geo_priors/transfer/manifest.csv", low_memory=False).drop(columns=["split", "fold", "rank"])
    undated = e6.date.isna()
    print(f"dropped {undated.sum()} New York Bight crops without a date")
    e6 = e6[~undated].reset_index(drop=True)
    bight = e6.subregion == "NewYorkBight"
    e6.loc[bight, ["lat", "lon"]] = NY_BIGHT

    arctic, arctic_pixels = arctic_crops()
    counts = arctic[(arctic.fold == "train") & arctic.label.str.contains(" ")].label.value_counts()
    classes = sorted(set(e6.label) | set(counts[counts >= MIN_NEW].index))
    df = pd.concat([e6, arctic], ignore_index=True)
    df["exact_location"] = df.subregion != "NewYorkBight"
    df["day"] = df.date.astype(str).str[:10]
    df["doy"] = pd.to_datetime(df.day).dt.dayofyear
    df["known"] = df.label.isin(classes)
    month = pd.to_datetime(df.day).dt.month

    south = df.subregion != "Arctic"
    df.loc[south, "fold"] = df[south].day.map(split_days(df[south], 3)).astype(str)
    # ~10% of Atlantic days tune the prior's weight. Days shared with the Gulf and the few very large days (one holds
    # nearly all snow geese) stay in training.
    size = df[df.region == "Atlantic"].day.value_counts()
    atlantic = sorted(set(size.index[size <= MAX_INNER_DAY]) - set(df[df.region == "Gulf"].day))
    inner = np.random.default_rng(1).choice(atlantic, round(0.1 * len(atlantic)), replace=False)
    df["inner"] = (df.region == "Atlantic") & df.day.isin(inner)

    df["target"] = np.select([df.subregion == "MidAtlantic", (df.subregion == "AtlanticNorth") & month.isin([1, 2]),
                              df.region == "Gulf", ~south], ["midatlantic", "winter", "gulf", "arctic"], "")
    for t in ("midatlantic", "winter", "gulf"):
        sel = df.target == t
        df.loc[sel, "half"] = df[sel].day.map(split_days(df[sel], 2)).map({0: "A", 1: "B"})
    pixels = np.lib.format.open_memmap(OUT / "crops.npy", mode="w+", dtype=np.uint8, shape=(len(df), 224, 224, 3))
    with ProcessPoolExecutor(16) as pool:
        for i, x in enumerate(pool.map(read_crop, e6.path, chunksize=64)):
            pixels[i] = x
    pixels[len(e6):] = arctic_pixels
    pixels.flush()

    # The same crop can be annotated twice. Use one copy, and none if the copies disagree.
    pixel_hash = pd.Series([hashlib.md5(x.tobytes()).hexdigest() for x in pixels], index=df.index)
    repeat = south & (pixel_hash.duplicated() | (df[south].groupby(pixel_hash[south]).label.transform("nunique") > 1).reindex(df.index, fill_value=False))
    df["known"] &= ~repeat
    print(f"{repeat.sum()} repeated or contradictory crops are not used")

    keep = ["path", "label", "known", "region", "subregion", "flight", "day", "doy", "lat", "lon", "exact_location",
            "basename", "fold", "inner", "target", "half"]
    df[keep].to_csv(OUT / "manifest.csv", index=False)
    (OUT / "classes.txt").write_text("\n".join(classes))


    print(f"{len(df):,} crops, {len(classes)} classes; new: {sorted(set(classes) - set(e6.label))}")
    print(df.pivot_table(index="subregion", columns="fold", values="label", aggfunc="size", fill_value=0))
    print(df[df.target != ""].groupby(["target", "half"], dropna=False).agg(
        n=("label", "size"), days=("day", "nunique"), flights=("flight", "nunique"), classes=("label", "nunique")))
    print("inner days", len(inner), "crops", (df.inner & df.known).sum())


if __name__ == "__main__":
    main()
