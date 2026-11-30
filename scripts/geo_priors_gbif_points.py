"""Raw GBIF occurrence points for the classifier's classes, for training a location encoder.

Per class x month: the first page over 2000-2026 plus the first page of one random year (300 records each;
deep offsets stall the GBIF API, so diversity comes from the year instead),
with coordinates, inside the study box (lat 24-47, lon -100 to -60). Writes
geo_priors/gbif_points.csv (label, lat, lon, date, datasetKey). Needs network (login node).
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path("/blue/ewhite/b.weinstein/BOEM/geo_priors")
BOX = {"decimalLatitude": "24,47", "decimalLongitude": "-100,-60"}
classes = (OUT / "eval_classes_0139af8c.txt").read_text().split("\n")
session = requests.Session()


def get(url: str, **params) -> dict:
    while True:  # GBIF rate-limits with 429 and sometimes stalls a connection; back off and retry
        try:
            r = session.get(url, timeout=(10, 30), params=params)
        except requests.exceptions.RequestException as e:
            print("  retry:", type(e).__name__, flush=True)
            time.sleep(5)
            continue
        if r.status_code != 429:
            break
        time.sleep(10)
    r.raise_for_status()
    time.sleep(0.3)
    return r.json()


def page(taxon: int, month: int, year: str = "2000,2026") -> dict:
    return get("https://api.gbif.org/v1/occurrence/search", taxonKey=taxon, month=month, limit=300,
               year=year, hasCoordinate="true", hasGeospatialIssue="false", **BOX)


def fetch(name: str) -> list[tuple]:
    rng = np.random.default_rng(sum(map(ord, name)))
    m = get("https://api.gbif.org/v1/species/match", name="Cheloniidae" if name.endswith(" sp") else name)
    taxon = m.get("acceptedUsageKey") or m.get("usageKey")
    if taxon is None:
        print("no GBIF match", name, flush=True)
        return []
    out = []
    for month in range(1, 13):
        first = page(taxon, month)
        results = first["results"]
        if first["count"] > 300:
            results += page(taxon, month, str(rng.integers(2000, 2026)))["results"]
        out += [(name, r["decimalLatitude"], r["decimalLongitude"], r["eventDate"][:10], r.get("datasetKey"))
                for r in results if r.get("eventDate")]
    print(f"{name}: taxon {taxon}, {len(out)} records", flush=True)
    return out


with ThreadPoolExecutor(6) as pool:  # each request is a few seconds server-side; a handful in flight is polite
    rows = [r for rs in pool.map(fetch, classes) for r in rs]
df = pd.DataFrame(rows, columns=["label", "lat", "lon", "date", "datasetKey"])
df.to_csv(OUT / "gbif_points.csv", index=False)
print(f"wrote {len(df):,} points, {df.label.nunique()} classes")
