"""Extend the GBIF points of the location encoder to the Alaskan Arctic (E8, see GEO_TRANSFER_PLAN.md).

geo_priors/gbif_points.csv covers the reference classes in the Atlantic/Gulf box only. This adds the reference classes in
the Arctic box, and the Arctic species in both boxes, with the same sampling: per class x month, the first page over
2000-2026 plus the first page of one random year. Needs network. Writes geo_transfer/gbif_points_added.csv.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path("/blue/ewhite/b.weinstein/BOEM")
SOUTH = {"decimalLatitude": "24,47", "decimalLongitude": "-100,-60"}
ARCTIC = {"decimalLatitude": "66,75", "decimalLongitude": "-170,-130"}
# Animals of the summer Beaufort/Chukchi surveys that the reference classifier lacks. Only those with labels become classes.
ARCTIC_SPECIES = [
    "Delphinapterus leucas", "Balaena mysticetus", "Eschrichtius robustus", "Odobenus rosmarus", "Pusa hispida",
    "Erignathus barbatus", "Phoca largha", "Histriophoca fasciata", "Ursus maritimus", "Xema sabini", "Larus hyperboreus",
    "Pagophila eburnea", "Rhodostethia rosea", "Stercorarius longicaudus", "Stercorarius parasiticus",
    "Stercorarius pomarinus", "Somateria spectabilis", "Somateria fischeri", "Polysticta stelleri", "Uria lomvia",
    "Gavia pacifica", "Gavia adamsii", "Anser albifrons", "Cygnus columbianus", "Puffinus tenuirostris"]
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


def fetch(job: tuple[str, str, dict]) -> list[tuple]:
    name, box_name, box = job
    rng = np.random.default_rng(sum(map(ord, name)))
    m = get("https://api.gbif.org/v1/species/match", name="Cheloniidae" if name == "Chelonioidea sp" else name)
    taxon = m.get("acceptedUsageKey") or m.get("usageKey")
    assert taxon and m["matchType"] != "HIGHERRANK", f"no GBIF match for {name}: {m}"

    def page(month: int, year: str) -> dict:
        return get("https://api.gbif.org/v1/occurrence/search", taxonKey=taxon, month=month, limit=300, year=year,
                   hasCoordinate="true", hasGeospatialIssue="false", **box)

    out = []
    for month in range(1, 13):
        first = page(month, "2000,2026")
        results = first["results"]
        if first["count"] > 300:
            results += page(month, str(rng.integers(2000, 2026)))["results"]
        out += [(name, r["decimalLatitude"], r["decimalLongitude"], r["eventDate"][:10], r.get("datasetKey"), box_name)
                for r in results if r.get("eventDate")]
    print(f"{name} [{box_name}]: {len(out)} records", flush=True)
    return out


if __name__ == "__main__":
    reference = (ROOT / "geo_priors/eval_classes_0139af8c.txt").read_text().split("\n")
    added = [n for n in ARCTIC_SPECIES if n not in reference]
    print(f"{len(added)} species beyond the reference classes: {added}", flush=True)
    jobs = [(n, "arctic", ARCTIC) for n in reference + added] + [(n, "south", SOUTH) for n in added]
    with ThreadPoolExecutor(6) as pool:
        rows = [r for rs in pool.map(fetch, jobs) for r in rs]
    df = pd.DataFrame(rows, columns=["label", "lat", "lon", "date", "datasetKey", "box"])
    df.to_csv(ROOT / "geo_transfer/gbif_points_added.csv", index=False)
    print(df.groupby("box").agg(points=("label", "size"), classes=("label", "nunique")))
