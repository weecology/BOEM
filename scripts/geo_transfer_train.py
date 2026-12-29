"""E9-E11 training (GEO_TRANSFER_PLAN.md). One GPU; every crop is held in GPU memory.

    python scripts/geo_transfer_train.py <stage> <task index>

  encoder  fit the GBIF-only location encoder that the "pretrained" arm starts from
  recipe   image model on E6's exact non-Gulf training crops, to compare this training loop with E6's
  e9       meta-model on all regions: 3 folds x {none, learned, pretrained}, then single-region image models
  e9_seeds two more seeds of the three meta-model arms
  source   E10 source models: every region except one target
  adapt    E10 curves: add 1, 2, 4 or 8 target flights to a source model, three random flight orders per half

The "none" arm also gets a post-hoc prior (arm B): an encoder fitted on GBIF plus the same crops the model trained on.
Outputs are logits, not scores: geo_transfer/runs/<name>.npz holds, for `test` and `val`, the row numbers in
manifest.csv, `image` logits, and the location term at the true place (`loc`) and at the place of a random crop from
another day (`shuffled`). scripts/geo_transfer_eval.py turns them into results.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy, logsigmoid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geo_classifier import GeoCropModel, LocationEncoder, fit_presence  # noqa: E402

ROOT = Path("/blue/ewhite/b.weinstein/BOEM")
OUT = ROOT / "geo_transfer"
RUNS = OUT / "runs"
EPOCHS, LR, BATCH = 20, 1e-4, 64
JITTER, JITTER_BIGHT = 0.25, 0.5  # s.d. in degrees added to training locations
REPLAY, REPEAT, ADAPT_EPOCHS = 100, 10, 8  # as in project_finetune.py
BUDGETS, ORDERS = (1, 2, 4, 8), (0, 1, 2)
GEO = ("none", "learned", "pretrained")
REGIONS = {"north": ["AtlanticNorth"], "mid": ["MidAtlantic", "NewYorkBight", "SouthAtlantic"], "gulf": ["GulfEast", "GulfWest"]}
TARGETS = ("midatlantic", "winter", "gulf", "arctic")
STAGES = {
    "encoder": [()],
    "recipe": [(1e-4,), (3e-4,)],
    "e9": [(f, g) for f in range(3) for g in GEO] + [(f, r) for f in range(3) for r in REGIONS],
    "e9_seeds": [(f, g, s) for s in (1, 2) for f in range(3) for g in GEO],
    "source": [(t, g) for t in TARGETS for g in ("none", "pretrained")],
    "adapt": [(t, g) for t in TARGETS for g in ("none", "pretrained")],
}

df = pd.read_csv(OUT / "manifest.csv", low_memory=False, keep_default_na=False, na_values={c: [""] for c in ("lat", "lon", "doy")})
df[["known", "inner", "exact_location"]] = df[["known", "inner", "exact_location"]].astype(str).eq("True")
classes = (OUT / "classes.txt").read_text().split("\n")
MEAN, STD = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) * 255 for v in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
Y = torch.tensor(df.label.map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int).to_numpy(), device="cuda")
LOC = torch.tensor(df[["lat", "lon", "doy"]].to_numpy(np.float32), device="cuda")
SPREAD = torch.tensor(np.where(df.exact_location, JITTER, JITTER_BIGHT).astype(np.float32), device="cuda")
PIXELS = None


def pixels(idx: torch.Tensor) -> torch.Tensor:
    global PIXELS
    if PIXELS is None:
        crops = np.load(OUT / "crops.npy", mmap_mode="r")
        PIXELS = torch.empty(crops.shape, dtype=torch.uint8, device="cuda")
        for i in range(0, len(crops), 4096):
            PIXELS[i:i + 4096] = torch.from_numpy(np.array(crops[i:i + 4096])).cuda()
    return (PIXELS[idx].permute(0, 3, 1, 2).float() - MEAN) / STD


def rows(mask) -> torch.Tensor:
    return torch.tensor(np.flatnonzero(mask), device="cuda")


def jittered(idx: torch.Tensor) -> torch.Tensor:
    loc = LOC[idx].clone()
    noise = torch.randn(len(idx), 2, device="cuda") * SPREAD[idx, None]
    loc[:, 1] += noise[:, 1] / torch.cos(torch.deg2rad(loc[:, 0]))
    loc[:, 0] += noise[:, 0]
    return loc


# ---------------------------------------------------------------- location priors

def gbif() -> tuple[torch.Tensor, torch.Tensor]:
    points = pd.concat([pd.read_csv(ROOT / "geo_priors/gbif_points.csv"), pd.read_csv(OUT / "gbif_points_added.csv")])
    points = points[points.label.isin(classes)].assign(doy=lambda d: pd.to_datetime(d.date, errors="coerce", format="mixed").dt.dayofyear)
    points = points.dropna(subset=["doy"])
    return (torch.tensor(points[["lat", "lon", "doy"]].to_numpy(np.float32), device="cuda"),
            torch.tensor(points.label.map({c: i for i, c in enumerate(classes)}).to_numpy(), device="cuda"))


def prior(train: torch.Tensor) -> LocationEncoder:
    """Presence encoder on GBIF plus one record per frame and species of the training crops."""
    first = ~df.iloc[train.cpu().numpy()].duplicated(["basename", "label"]).to_numpy()
    seen = train[torch.tensor(first, device="cuda")]
    loc, y = gbif()
    return fit_presence(torch.cat([loc, LOC[seen]]), torch.cat([y, Y[seen]]),
                        np.repeat(["gbif", "boem"], [len(y), len(seen)]), len(classes))


# ---------------------------------------------------------------- image model

def new_model(geo: str) -> GeoCropModel:
    model = GeoCropModel(geo=geo)
    model.label_dict = {c: i for i, c in enumerate(classes)}
    model.create_model(len(classes))
    if geo == "pretrained":
        model.location.load_state_dict(torch.load(OUT / "encoder_gbif.pt"))
    return model.cuda()


def load_model(name: str, geo: str) -> GeoCropModel:
    model = new_model(geo)
    model.load_state_dict(torch.load(OUT / f"models/{name}.pt"))
    return model


def optimize(model: GeoCropModel, epochs: list[torch.Tensor], lr: float) -> None:
    """AdamW with a cosine schedule over the given row numbers per epoch. The location term learns 10x faster: it is
    small and starts either random or on another task."""
    location = [p for n, p in model.named_parameters() if n.startswith("location.") and p.requires_grad]
    image = [p for n, p in model.named_parameters() if not n.startswith("location.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": image, "lr": lr}, {"params": location, "lr": min(10 * lr, 1e-3)}])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, sum(len(e) // BATCH for e in epochs))
    model.train()
    if not model.model.conv1.weight.requires_grad:
        model.model.eval()  # frozen backbone: keep its batch-norm statistics too
    for n, epoch in enumerate(epochs):
        order, total = epoch[torch.randperm(len(epoch), device="cuda")], 0.0
        for idx in order[:len(order) // BATCH * BATCH].split(BATCH):
            x = pixels(idx)
            flip = torch.rand(len(idx), device="cuda") < 0.5
            x[flip] = x[flip].flip(3)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, jittered(idx))
            loss = cross_entropy(logits.float(), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.detach()
        print(f"  epoch {n}: {len(epoch)} crops, loss {total / (len(epoch) // BATCH):.3f}", flush=True)
    model.eval()


@torch.no_grad()
def image_logits(model: GeoCropModel, idx: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([model(pixels(i)).float() for i in idx.split(512)])


def elsewhere(idx: torch.Tensor) -> torch.Tensor:
    """For each row, a random row of the same set from another day (seeded, so every arm gets the same places)."""
    day, rng = df.day.to_numpy()[idx.cpu().numpy()], np.random.default_rng(0)
    pick = rng.integers(len(idx), size=len(idx))
    while (same := day[pick] == day).any():
        pick[same] = rng.integers(len(idx), size=same.sum())
    return idx[torch.tensor(pick, device="cuda")]


@torch.no_grad()
def save(name: str, model: GeoCropModel, location: LocationEncoder, test: torch.Tensor, val: torch.Tensor) -> None:
    out = {}
    for part, idx in (("test", test), ("val", val)):
        out[f"{part}_rows"] = idx.cpu().numpy()
        out[f"{part}_image"] = image_logits(model, idx).cpu().numpy().astype(np.float32)
        out[f"{part}_loc"] = logsigmoid(location(LOC[idx])).cpu().numpy().astype(np.float32)
        out[f"{part}_shuffled"] = logsigmoid(location(LOC[elsewhere(idx)])).cpu().numpy().astype(np.float32)
        z = torch.tensor(out[f"{part}_image"]).cuda()
        ok = Y[idx] >= 0
        both = z + torch.tensor(out[f"{part}_loc"]).cuda()
        print(f"{name} {part}: n {int(ok.sum())}, image {(z.argmax(1) == Y[idx])[ok].float().mean():.4f}, "
              f"with location (weight 1) {(both.argmax(1) == Y[idx])[ok].float().mean():.4f}", flush=True)
    RUNS.mkdir(exist_ok=True)
    np.savez_compressed(RUNS / f"{name}.npz", **out)


def fit(name: str, geo: str, train: torch.Tensor, test: torch.Tensor, val: torch.Tensor, lr: float = LR) -> None:
    print(f"{name}: {len(train):,} train, {len(test):,} test, {len(val):,} val", flush=True)
    model = new_model(geo)
    optimize(model, [train] * EPOCHS, lr)
    (OUT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), OUT / f"models/{name}.pt")
    save(name, model, prior(train) if geo == "none" else model.location.eval(), test, val)


# ---------------------------------------------------------------- stages

def encoder() -> None:
    loc, y = gbif()
    print(f"{len(y):,} GBIF points, {len(y.unique())} of {len(classes)} classes", flush=True)
    torch.save(fit_presence(loc, y, np.repeat("gbif", len(y)), len(classes)).state_dict(), OUT / "encoder_gbif.pt")


def recipe(lr: float) -> None:
    fit(f"recipe_lr{lr:g}", "none", rows(df.path.str.contains("/crops/train/")), rows(df.region == "Gulf"),
        rows(df.path.str.contains("/crops/val/")), lr)


def e9_seeds(fold: int, arm: str, seed: int) -> None:
    """Repeats of the three arms, to separate the effect of location from run-to-run noise."""
    torch.manual_seed(1000 * seed + 10 * fold + GEO.index(arm))
    e9(fold, arm, f"_s{seed}")


def e9(fold: int, arm: str, suffix: str = "") -> None:
    arctic, k = df.region == "Arctic", str(fold)
    test = ~arctic & (df.fold == k) | arctic & (df.fold == "test")
    train = df.known & ~df.inner & (~arctic & (df.fold != k) | arctic & (df.fold == "train"))
    val = df.inner & (df.fold != k)
    if arm in REGIONS:
        train &= df.subregion.isin(REGIONS[arm])
        test &= df.subregion.isin(REGIONS[arm])
    fit(f"e9_{arm}_f{fold}{suffix}", arm if arm in GEO else "none", rows(train), rows(test), rows(val))


def source_mask(target: str) -> pd.Series:
    """Rows a source model may see: nothing from the target, and nothing next to it in place or season."""
    month = pd.to_datetime(df.day).dt.month
    return ~{"midatlantic": df.subregion.isin(["MidAtlantic", "NewYorkBight"]),
             "winter": (df.region == "Atlantic") & month.isin([1, 2]),
             "gulf": df.region == "Gulf",
             "arctic": df.region == "Arctic"}[target]


def source_rows(target: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(training rows, prior-tuning rows) of a source model. Arctic holdout flights are never trained on."""
    ok = source_mask(target) & df.known & (df.fold != "test")
    return rows(ok & ~df.inner), rows(ok & df.inner)


def source(target: str, geo: str) -> None:
    train, val = source_rows(target)
    test = rows((df.target == target) & (df.fold != "train"))
    fit(f"source_{target}_{geo}", geo, train, test, val)


def mix(local: torch.Tensor, train: torch.Tensor) -> torch.Tensor:
    """One epoch: up to REPLAY source crops per class, and local crops repeated up to REPEAT times, at most REPLAY per class."""
    out = []
    for c in Y[train].unique():
        pool = train[Y[train] == c]
        out.append(pool[torch.randperm(len(pool), device="cuda")[:REPLAY]])
    for c in Y[local].unique():
        pool = local[Y[local] == c]
        k = min(REPLAY, REPEAT * len(pool))
        out.append(pool[torch.randperm(len(pool), device="cuda")[:k]] if k <= len(pool)
                   else pool[torch.randint(len(pool), (k,), device="cuda")])
    return torch.cat(out)


def adapt(target: str, geo: str) -> None:
    train, val = source_rows(target)
    arctic = target == "arctic"
    for half in ["train"] if arctic else ["A", "B"]:
        in_target = df.target == target
        pool = in_target & df.known & (df.fold == "train" if arctic else df.half == half)
        test = rows(in_target & (df.fold == "test" if arctic else df.half != half))
        flights = sorted(df[pool].flight.unique())
        for order in ORDERS:
            chosen = np.random.default_rng(order).permutation(flights)
            for budget in [len(flights)] if arctic else [b for b in BUDGETS if b <= len(flights)]:
                local = rows(pool & df.flight.isin(chosen[:budget]))
                torch.manual_seed(order)
                location = prior(torch.cat([train, local])) if geo == "none" else None
                for method in ("full", "head"):
                    model = load_model(f"source_{target}_{geo}", geo)
                    if method == "head":  # the location head and the final image layer only
                        for n, p in model.named_parameters():
                            p.requires_grad_(n.startswith(("location.head", "model.fc")))
                    epochs = [mix(local, train) for _ in range(ADAPT_EPOCHS)]
                    optimize(model, epochs, LR if method == "full" else 1e-3)
                    print(f"{len(local)} local crops from {budget} flights", flush=True)
                    save(f"adapt_{target}_{geo}_{half}_o{order}_b{budget}_{method}", model, location or model.location.eval(), test, val)


if __name__ == "__main__":
    stage, task = sys.argv[1], int(sys.argv[2])
    torch.manual_seed(task)
    torch.backends.cudnn.benchmark = True
    print(stage, STAGES[stage][task], flush=True)
    globals()[stage](*STAGES[stage][task])
