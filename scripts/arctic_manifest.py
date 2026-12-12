"""Build the NOAA 2025 bowhead (Arctic) frame manifest, per-flight symlink dirs and report metadata.

Each pipeline "flight" is one camera folder:
  KAMERA: <date>_KAMERA_<fl>_<C|L|R>       (one view of one KAMERA flight; RGB only, IR .tif excluded)
  Nikon:  <date>_NIKON_<flight>_<folder>   (one Nikon card folder)

Outputs under ARCTIC_ROOT:
  manifest.csv                      one row per RGB frame
  imagery/<flight>/                 symlinks to the RGB originals. The pipeline globs *.tif too, so pointing it
                                    at KAMERA folders directly would also run the IR frames. Nikon links are prefixed
                                    with the flight name because the KBB_#### counter repeats across cards.
  metadata/<flight>_captures.csv    Basename, Lat, Lon, Alt, FlightLine, Date (what report.load_geospatial_metadata reads)
  metadata/<flight>_cameras.csv     Width, Height

Only symlinks and CSVs are written; the originals are never touched.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # KAMERA frames are 122 MP

SRC = Path("/blue/ewhite/b.weinstein/BOEM/NOAA/2025_bowhead")
ARCTIC_ROOT = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
VIEW = {"center_view": "C", "left_view": "L", "right_view": "R"}
KAMERA_NAME = re.compile(r"bowheads_2025_(fl\d+)_([CLR])_(\d{8})_(\d{6}\.\d+)_rgb$")


def _kamera_row(jpg: Path) -> dict:
    fl, view, date, time = KAMERA_NAME.match(jpg.stem).groups()
    meta = jpg.with_name(jpg.name.replace("_rgb.jpg", "_meta.json"))
    ins = json.loads(meta.read_text())["ins"] if meta.exists() else {}
    ir = jpg.with_name(jpg.name.replace("_rgb.jpg", "_ir.tif"))
    return dict(
        team="KAMERA", flight=f"{date}_KAMERA_{fl}_{view}", source_path=str(jpg), link_name=jpg.name,
        datetime=pd.to_datetime(f"{date} {time}", format="%Y%m%d %H%M%S.%f"),
        lat=ins.get("latitude"), lon=ins.get("longitude"), alt=ins.get("altitude"),
        ir_path=str(ir) if ir.exists() else None, bytes=jpg.stat().st_size,
    )


def kamera() -> pd.DataFrame:
    jpgs = sorted(p for p in SRC.glob("TEAM_A_KAMERA/fl*/images_*/*_view/*_rgb.jpg") if not p.name.startswith("._"))
    with ThreadPoolExecutor(32) as pool:
        df = pd.DataFrame(pool.map(_kamera_row, jpgs))
    # Flights cross midnight UTC; name each by its first date so a flight stays one unit (held-out splits, reports).
    fl, view = df.flight.str.extract(r"_KAMERA_(fl\d+)_([CLR])$").T.values
    first = df.groupby(fl).datetime.transform("min").dt.strftime("%Y%m%d")
    df["flight"] = first + "_KAMERA_" + fl + "_" + view
    return df


def nikon() -> pd.DataFrame:
    jpgs = sorted(p for p in SRC.glob("TEAM_B/*_*/*NCZ_8/*.JPG") if not p.name.startswith("._"))  # skip macOS ._ forks
    df = pd.DataFrame({"source_path": [str(p) for p in jpgs]})
    df["survey"] = [p.parent.parent.name for p in jpgs]  # e.g. 08012025_202
    df["folder"] = [p.parent.name for p in jpgs]
    df["FileName"] = [p.name for p in jpgs]
    df["bytes"] = [p.stat().st_size for p in jpgs]

    exif_dir = SRC / "TEAM_B/exif_data"
    def read(suffix):
        frames = [pd.read_csv(f).assign(key=f.name.removesuffix(suffix)) for f in exif_dir.glob(f"*{suffix}")]
        return pd.concat(frames)[lambda d: ~d.duplicated(["key", "FileName"])]
    latlon = read("_exif_latlong.csv")[["key", "FileName", "DateTimeOriginal", "latitude", "longitude"]]
    times = read("_exif.csv")[["key", "FileName", "DateTimeOriginal"]].rename(columns={"DateTimeOriginal": "dt_exif"})

    df["key"] = df.survey + "_" + df.folder
    df = df.merge(latlon, on=["key", "FileName"], how="left").merge(times, on=["key", "FileName"], how="left")
    dt = pd.to_datetime(df.DateTimeOriginal, utc=True).dt.tz_localize(None)
    dt = dt.fillna(pd.to_datetime(df.dt_exif, format="%Y:%m:%d %H:%M:%S"))
    date = pd.to_datetime(df.survey.str[:8], format="%m%d%Y").dt.strftime("%Y%m%d")
    df["flight"] = date + "_NIKON_" + df.survey.str[9:] + "_" + df.folder
    return pd.DataFrame(dict(
        team="NIKON", flight=df.flight, source_path=df.source_path, link_name=df.flight + "_" + df.FileName,
        datetime=dt, lat=df.latitude, lon=df.longitude, alt=None, ir_path=None, bytes=df.bytes,
    ))


def image_size(path: str) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def main():
    manifest = pd.concat([kamera(), nikon()], ignore_index=True)
    assert manifest.link_name.is_unique, manifest[manifest.link_name.duplicated(keep=False)]
    manifest["basename"] = manifest.link_name.map(lambda n: Path(n).stem)

    # Frame size is fixed per camera; confirm on the first and last frame of every flight.
    sizes = {f: {image_size(g.source_path.iloc[0]), image_size(g.source_path.iloc[-1])}
             for f, g in manifest.groupby("flight")}
    assert all(len(s) == 1 for s in sizes.values()), sizes
    manifest["width"], manifest["height"] = zip(*manifest.flight.map(lambda f: next(iter(sizes[f]))))

    (ARCTIC_ROOT / "metadata").mkdir(parents=True, exist_ok=True)
    for flight, g in manifest.groupby("flight"):
        link_dir = ARCTIC_ROOT / "imagery" / flight
        link_dir.mkdir(parents=True, exist_ok=True)
        for src, name in zip(g.source_path, g.link_name):
            link = link_dir / name
            if not link.is_symlink():
                link.symlink_to(src)
        pd.DataFrame(dict(Basename=g.basename, Lat=g.lat, Lon=g.lon, Alt=g.alt, FlightLine=flight,
                          Date=g.datetime.dt.strftime("%Y-%m-%d"), Time=g.datetime)).to_csv(
            ARCTIC_ROOT / "metadata" / f"{flight}_captures.csv", index=False)
        pd.DataFrame(dict(Width=[g.width.iloc[0]], Height=[g.height.iloc[0]])).to_csv(
            ARCTIC_ROOT / "metadata" / f"{flight}_cameras.csv", index=False)

    manifest["image_dir"] = str(ARCTIC_ROOT / "imagery") + "/" + manifest.flight
    manifest.drop(columns="link_name").to_csv(ARCTIC_ROOT / "manifest.csv", index=False)

    summary = manifest.groupby(["team", "flight"]).agg(
        frames=("basename", "size"), no_position=("lat", lambda s: s.isna().sum()),
        TB=("bytes", lambda b: round(b.sum() / 1e12, 3)), width=("width", "first"), height=("height", "first"))
    print(summary.to_string())
    print(summary.groupby("team")[["frames", "no_position", "TB"]].sum().to_string())


if __name__ == "__main__":
    main()
