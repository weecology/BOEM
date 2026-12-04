"""All GBIF records of the classifier's classes in the open Gulf (no per-month cap, unlike geo_priors_gbif_points.py).

The capped, coast-heavy download holds 11 frigatebird points out here; GBIF has 134. The rest is mostly
NOAA SEFSC "GoMex Oceanic" ship surveys. No year filter, because those cruises are from the 1990s.
Writes geo_priors/gbif_offshore_gulf.csv. Needs network.
"""
from pathlib import Path

import pandas as pd
import requests

OUT = Path("/blue/ewhite/b.weinstein/BOEM/geo_priors")
POLYGON = "POLYGON((-96 25,-84.5 25,-84.5 28.8,-88 28.8,-96 27.3,-96 25))"
API = "https://api.gbif.org/v1"
classes = (OUT / "eval_classes_0139af8c.txt").read_text().split("\n")
session = requests.Session()
session.mount("https://", requests.adapters.HTTPAdapter(
    max_retries=requests.adapters.Retry(8, backoff_factor=2, status_forcelist=[429, 500, 502, 503])))


def get(path: str, **params) -> dict:
    r = session.get(f"{API}/{path}", params=params, timeout=60)
    r.raise_for_status()
    return r.json()


rows = []
for name in classes:
    m = get("species/match", name="Cheloniidae" if name.endswith(" sp") else name)
    taxon = m.get("acceptedUsageKey") or m.get("usageKey")
    if taxon is None:
        print("no GBIF match", name)
        continue
    offset, end, n = 0, False, len(rows)
    while not end:
        page = get("occurrence/search", taxonKey=taxon, geometry=POLYGON, hasCoordinate="true",
                   hasGeospatialIssue="false", limit=300, offset=offset)
        rows += [(name, r["decimalLatitude"], r["decimalLongitude"], r["eventDate"][:10], r.get("datasetKey"))
                 for r in page["results"] if r.get("eventDate")]
        offset, end = offset + 300, page["endOfRecords"]
    print(f"{name}: {len(rows) - n}", flush=True)
df = pd.DataFrame(rows, columns=["label", "lat", "lon", "date", "datasetKey"])
df.to_csv(OUT / "gbif_offshore_gulf.csv", index=False)
print(f"wrote {len(df):,} points, {df.label.nunique()} classes")
