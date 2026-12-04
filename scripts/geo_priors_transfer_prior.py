"""Location priors for the transfer experiment, one task per classifier run (0-8) plus one for tuning (9). CPU.

Each run's encoder sees exactly what its classifier saw (non-Gulf crops plus the same Gulf flights) and GBIF. Two variants:
`gbif` (the coast-heavy GBIF download) and `gbif_off` (plus the open-Gulf ship-survey records).
Task 9 scores the non-Gulf validation crops with encoders that never saw that crop's flight, so the prior's weight can be
tuned without any Gulf label. Writes geo_priors/transfer/priors/<run or val>_<variant>.npy, row-aligned to the crops.
"""
import sys

import numpy as np
import pandas as pd

import geo_priors_sinr as G
from geo_priors_transfer_train import OUT, RUNS, run_split

(OUT / "priors").mkdir(exist_ok=True)
df = pd.read_csv(OUT / "manifest.csv", low_memory=False)
base = df[(df.split == "base_train") & df.lat.notna()]
sources = {"gbif": [G.load_gbif()], "gbif_off": [G.load_gbif(), G.load_offshore()]}


def presence(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.drop_duplicates(["basename", "label"])
    return pd.DataFrame({"label": rows.label, "lat": rows.lat, "lon": rows.lon, "doy": G.doy(rows.date), "src": "boem"})


score = lambda m, rows: G.log_presence(m, rows.lat, rows.lon, G.doy(rows.date))
task = int(sys.argv[1])
for variant, outside in sources.items():
    if task < len(RUNS):
        pool, pct = RUNS[task]
        added, test = run_split(df, pool, pct)
        m = G.train(pd.concat([presence(pd.concat([base, added])), *outside]))
        np.save(OUT / "priors" / f"{pool}{pct}_{variant}.npy", score(m, test))
    else:
        val = df[(df.split == "base_val") & df.lat.notna()]
        half, lp = G.fold_of(val.flight), np.zeros((len(val), len(G.classes)))
        for f in (0, 1):
            m = G.train(pd.concat([presence(base[G.fold_of(base.flight) != f]), *outside]))
            lp[half == f] = score(m, val[half == f])
        np.save(OUT / "priors" / f"val_{variant}.npy", lp)
        val.to_csv(OUT / "priors" / "val_rows.csv", index=False)
