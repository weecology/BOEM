"""Score the location-aware classifier runs (GEO_TRANSFER_PLAN.md): python scripts/geo_transfer_eval.py e9|e10|arctic

Reads geo_transfer/runs/*.npz, writes geo_transfer/results/*.csv. "species" is the mean over species with at least
MIN_BOXES test boxes in that region of the share of their boxes named right; "box" is the share of all boxes. Intervals and
paired differences come from resampling test flights (survey days in the New York Bight, which has no flights).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/blue/ewhite/b.weinstein/BOEM/geo_transfer")
RUNS, RESULTS = OUT / "runs", OUT / "results"
WEIGHTS = [0, 0.25, 0.5, 1, 2, 4, 8]
MIN_BOXES, B = 10, 1000
GULL_FLIGHT = "20241220_104800"  # one flock of dim, sitting herring gulls: a third of all Gulf boxes

df = pd.read_csv(OUT / "manifest.csv", low_memory=False)
df["unit"] = df.flight.fillna(df.day)
classes = np.array((OUT / "classes.txt").read_text().split("\n"))
label = df.label.to_numpy()


def species_mean(names: np.ndarray, right: np.ndarray) -> float:
    return pd.Series(np.asarray(right, float)).groupby(np.asarray(names)).mean().mean()


def prior_weight(z) -> float:
    """Weight of the post-hoc prior with the best species average on the tuning days."""
    truth = label[z["val_rows"]]
    return max(WEIGHTS, key=lambda w: species_mean(truth, classes[(z["val_image"] + w * z["val_loc"]).argmax(1)] == truth))


def right(z, part: str, term: str | None, weight: float = 1) -> np.ndarray:
    logits = z[f"{part}_image"] + (weight * z[f"{part}_{term}"] if term else 0)
    return classes[logits.argmax(1)] == label[z[f"{part}_rows"]]


def bootstrap(d: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    """Species average of each column for B resamples of the flights."""
    unit, cls = (d[c].astype("category").cat.codes.to_numpy().astype(int) for c in ("unit", "label"))
    shape = (unit.max() + 1, cls.max() + 1)
    table = lambda v: np.bincount(unit * shape[1] + cls, v, shape[0] * shape[1]).reshape(shape)
    draws = np.random.default_rng(0).multinomial(shape[0], np.full(shape[0], 1 / shape[0]), size=B)
    n = draws @ table(np.ones(len(d)))
    with np.errstate(invalid="ignore"):
        return {c: np.nanmean(draws @ table(d[c].to_numpy(float)) / n, axis=1) for c in columns}


def e9() -> None:
    """Correctness of each box is averaged over the seeds, so an interval covers which flights were sampled; the spread
    between seeds is printed separately. B1 is the prior at weight 1, the weight C and D use: the tuned weight (B) swings
    between folds because the tuning days are few. B1 was added after seeing the tuned weights of seed 0."""
    parts, weights = [], {}
    for fold in range(3):
        for seed, suffix in enumerate(("", "_s1", "_s2")):
            z = {g: np.load(RUNS / f"e9_{g}_f{fold}{suffix}.npz") for g in ("none", "learned", "pretrained")}
            w = weights[fold, seed] = prior_weight(z["none"])
            rows = z["none"]["test_rows"]
            d = df.iloc[rows][["label", "known", "region", "subregion", "unit"]].assign(row=rows, fold=fold, seed=seed)
            d["A"], d["B"] = right(z["none"], "test", None), right(z["none"], "test", "loc", w)
            d["B1"], d["B1_wrong_place"] = right(z["none"], "test", "loc"), right(z["none"], "test", "shuffled")
            for arm, g in (("C", "learned"), ("D", "pretrained")):
                d[arm], d[f"{arm}_hidden"] = right(z[g], "test", "loc"), right(z[g], "test", None)
                d[f"{arm}_wrong_place"] = right(z[g], "test", "shuffled")
            d["single_region"] = np.nan
            for region in ("north", "mid", "gulf"):
                s = np.load(RUNS / f"e9_{region}_f{fold}.npz")  # one seed
                d.loc[np.isin(rows, s["test_rows"]), "single_region"] = right(s, "test", None).astype(float)
            parts.append(d[d.known & (d.region != "Arctic")])
    d = pd.concat(parts, ignore_index=True)
    print("prior weight per (fold, seed):", weights)
    columns = ["A", "B", "B1", "B1_wrong_place", "C", "C_hidden", "C_wrong_place", "D", "D_hidden", "D_wrong_place", "single_region"]
    d[columns] = d[columns].astype(float)
    for name, g in (("all regions", d), ("Gulf", d[d.region == "Gulf"])):
        n = g[g.seed == 0].label.value_counts()
        g = g[g.label.map(n) >= MIN_BOXES]
        print(f"species average per seed, {name}")
        print((100 * g.groupby(["seed", "label"])[columns[:-1]].mean().groupby("seed").mean()).round(1).to_string())
    d = d.groupby(["row", "label", "region", "subregion", "unit", "fold"], as_index=False)[columns].mean()
    d.to_csv(RESULTS / "e9_per_box.csv", index=False)
    groups = {"all regions": d, "Gulf": d[d.region == "Gulf"], "Gulf without the gull flight": d[(d.region == "Gulf") & (d.unit != GULL_FLIGHT)],
              **{r: g for r, g in d.groupby("subregion")}}
    out = []
    for name, g in groups.items():
        common = g[g.label.map(g.label.value_counts()) >= MIN_BOXES]
        cols = [c for c in columns if g[c].notna().all()]
        if common.empty:
            continue
        boot = bootstrap(common, cols)
        for c in cols:
            q = lambda x: np.percentile(x, [2.5, 97.5]) * 100
            for metric, base in (("vs_A", "A"), ("vs_B1", "B1")):
                boot[metric] = boot[c] - boot[base]
            point = species_mean(common.label, common[c].to_numpy(float))
            out.append({"region": name, "arm": c, "boxes": len(g), "species_n": common.label.nunique(), "flights": g.unit.nunique(),
                        "box": 100 * g[c].astype(float).mean(), "species": 100 * point, "lo": q(boot[c])[0], "hi": q(boot[c])[1],
                        **{f"{m}{s}": v for m, b in (("vs_A", "A"), ("vs_B1", "B1")) for s, v in
                           (("", 100 * (point - species_mean(common.label, common[b].to_numpy(float)))), ("_lo", q(boot[m])[0]), ("_hi", q(boot[m])[1]))}})
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "e9_summary.csv", index=False)
    print(res.round(1).to_string(index=False))


def e10() -> None:
    out = []
    for target in ("midatlantic", "winter", "gulf"):
        sources = {g: np.load(RUNS / f"source_{target}_{g}.npz") for g in ("none", "pretrained")}
        w = prior_weight(sources["none"])
        in_target = df[(df.target == target) & df.known]
        common = set(in_target.label.value_counts().loc[lambda n: n >= MIN_BOXES].index)

        def add(z, geo, half, order, budget, method):
            at = z["test_rows"]
            keep = np.isin(label[at], list(common)) & (df.half.to_numpy()[at] != half)
            new = df[(df.target == target) & (df.half == half)]
            used = new.flight.isin(np.random.default_rng(order).permutation(sorted(new[new.known].flight.unique()))[:budget])
            for arm, term, weight in ([("A", None, 0), ("B", "loc", w), ("B1", "loc", 1)] if geo == "none" else [("D", "loc", 1)]):
                ok, val = right(z, "test", term, weight), right(z, "val", term, weight)
                out.append({"target": target, "arm": arm, "method": method, "half": half, "order": order, "flights": budget,
                            "local_boxes": int(used.sum()), "species": 100 * species_mean(label[at][keep], ok[keep]),
                            "box": 100 * ok[keep].mean(), "source_species": 100 * species_mean(label[z["val_rows"]], val)})

        for geo, z0 in sources.items():
            for half in "AB":
                for order in range(3):
                    for method in ("full", "head"):
                        add(z0, geo, half, order, 0, method)
                        for b in (1, 2, 4, 8):
                            if (p := RUNS / f"adapt_{target}_{geo}_{half}_o{order}_b{b}_{method}.npz").exists():
                                add(np.load(p), geo, half, order, b, method)
        print(target, "prior weight", w, "species", len(common))
    d = pd.DataFrame(out)
    d.to_csv(RESULTS / "e10_runs.csv", index=False)
    d = d[d.groupby(["target", "flights"]).half.transform("nunique") == 2]  # one MidAtlantic half has only 6 flights
    # mean over halves and orders; the spread is over the three flight orders (each averaged over halves)
    per_order = d.groupby(["target", "method", "flights", "arm", "order"])[["species", "box", "source_species", "local_boxes"]].mean()
    res = per_order.groupby(level=[0, 1, 2, 3]).agg(["mean", "std"]).drop(columns=[("local_boxes", "std")])
    res.columns = ["_".join(c).removesuffix("_mean") for c in res.columns]
    res.to_csv(RESULTS / "e10_summary.csv")
    print(res.round(1).to_string())


def arctic() -> None:
    """Zero-shot and adapted Arctic Test: what each true taxon is called."""
    runs = sorted(RUNS.glob("source_arctic_*.npz")) + sorted(RUNS.glob("adapt_arctic_*.npz"))
    w = prior_weight(np.load(RUNS / "source_arctic_none.npz"))
    rows = []
    for p in runs:
        z = np.load(p)
        for arm, term, weight in ([("A", None, 0), ("B", "loc", w)] if "_none" in p.stem else [("D", "loc", 1), ("D_hidden", None, 0)]):
            named = classes[(z["test_image"] + (weight * z[f"test_{term}"] if term else 0)).argmax(1)]
            for truth, g in pd.Series(named).groupby(label[z["test_rows"]]):
                rows.append({"run": p.stem, "arm": arm, "truth": truth, "n": len(g), "right": int((g == truth).sum()),
                             "named": ", ".join(f"{k} {v}" for k, v in g.value_counts().head(5).items())})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "arctic_named.csv", index=False)
    print("prior weight", w)
    print(res.to_string(index=False))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    globals()[sys.argv[1]]()
