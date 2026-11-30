"""SINR-style location encoder (Cole et al. 2023): (lat, lon, day-of-year) -> embedding -> per-class presence.

The rows of the final linear layer are the species embeddings. Three data arms:
  boem      : classifier training crops with coordinates (e0_crops_0139af8c.csv), one row per frame x class
  gbif      : GBIF occurrence points (geo_priors_gbif_points.py)
  boem_gbif : both
Loss is SINR's "assume negative, full": the observed class is positive, every other class at that
location is a weak negative, and every class is negative at a uniformly random location in the box.

Evaluation reuses E2: held-out human boxes, cached 0139af8c logits, adjusted = logit + lam * log sigma(z).
Encoders that see BOEM data are trained once per flight half, WITHOUT that half's flights, and scored on it;
lam is tuned on the other half. Usage: python geo_priors_sinr.py boem|gbif|boem_gbif
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

D = Path("/blue/ewhite/b.weinstein/BOEM/geo_priors")
LAT, LON = (24.0, 47.0), (-100.0, -60.0)
torch.manual_seed(0)
torch.set_num_threads(2)

classes = (D / "eval_classes_0139af8c.txt").read_text().split("\n")
cidx = {c: i for i, c in enumerate(classes)}
fold_of = lambda s: (pd.util.hash_array(s.to_numpy()) % 2).astype(int)


def doy(dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(dates, errors="coerce").dt.dayofyear.to_numpy(float)


def load_boem() -> pd.DataFrame:
    df = pd.read_csv(D / "e0_crops_0139af8c.csv").dropna(subset=["lat"])
    df = df[df.label.isin(cidx)].drop_duplicates(["basename", "label"])
    return pd.DataFrame({"label": df.label, "lat": df.lat, "lon": df.lon, "doy": doy(df.date),
                         "fold": fold_of(df.flight), "src": "boem"})


def load_gbif() -> pd.DataFrame:
    df = pd.read_csv(D / "gbif_points.csv")
    df = df.assign(doy=doy(df.date)).dropna(subset=["doy"])
    return pd.DataFrame({"label": df.label, "lat": df.lat, "lon": df.lon, "doy": df.doy, "fold": -1, "src": "gbif"})


def features(lat, lon, day) -> torch.Tensor:
    """Multi-frequency Fourier features over the study box, circular in day of year."""
    x = torch.as_tensor((np.asarray(lon) - np.mean(LON)) / (np.ptp(LON) / 2), dtype=torch.float32)[:, None]
    y = torch.as_tensor((np.asarray(lat) - np.mean(LAT)) / (np.ptp(LAT) / 2), dtype=torch.float32)[:, None]
    t = torch.as_tensor(2 * np.pi * (np.asarray(day) - 1) / 365.0, dtype=torch.float32)[:, None]
    f = torch.tensor([1.0, 2.0, 4.0, 8.0]) * np.pi / 2
    return torch.cat([torch.sin(x * f), torch.cos(x * f), torch.sin(y * f), torch.cos(y * f),
                      torch.sin(t), torch.cos(t), torch.sin(2 * t), torch.cos(2 * t)], 1)


class ResBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, d), nn.ReLU())

    def forward(self, x):
        return x + self.net(x)


class SINR(nn.Module):
    def __init__(self, n_in: int = 20, d: int = 256, n_cls: int = len(classes)):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), *[ResBlock(d) for _ in range(4)])
        self.head = nn.Linear(d, n_cls)  # head.weight rows = species embeddings

    def forward(self, feats):
        return self.head(self.encoder(feats))


def train(df: pd.DataFrame, epochs: int = 30, pos_weight: float = 16.0) -> SINR:
    model = SINR()
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    feats, y = features(df.lat, df.lon, df.doy), torch.as_tensor(df.label.map(cidx).to_numpy())
    # rebalance the two sources so GBIF's volume does not drown BOEM's at-sea records
    w = torch.as_tensor(np.where(df.src == "boem", 1.0 / max((df.src == "boem").mean(), 1e-9),
                                 1.0 / max((df.src == "gbif").mean(), 1e-9)), dtype=torch.float32)
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(df), replacement=True)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(feats, y), batch_size=1024, sampler=sampler)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(loader))
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            n = len(yb)
            rand = features(np.random.uniform(*LAT, n), np.random.uniform(*LON, n), np.random.uniform(1, 366, n))
            p = torch.sigmoid(model(torch.cat([xb, rand])))
            p_obs, p_rand = p[:n], p[n:]
            pos = p_obs[torch.arange(n), yb]
            neg = torch.log1p(-p_obs.clamp(max=1 - 1e-5))
            neg[torch.arange(n), yb] = 0
            loss = (-pos_weight * torch.log(pos.clamp(min=1e-5)) - neg.sum(1)
                    - torch.log1p(-p_rand.clamp(max=1 - 1e-5)).sum(1)).mean() / len(classes)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * n
        if epoch % 10 == 9:
            print(f"  epoch {epoch + 1}: loss {total / len(df):.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def log_presence(model: SINR, lat, lon, day) -> np.ndarray:
    return torch.nn.functional.logsigmoid(model(features(lat, lon, day))).numpy()


def main(ARM: str):
    OUT = D / "sinr" / ARM
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.concat([load() for load in {"boem": [load_boem], "gbif": [load_gbif],
                                          "boem_gbif": [load_boem, load_gbif]}[ARM]])
    print(f"[{ARM}] {len(data):,} presence rows, {data.label.nunique()} classes; by source {data.src.value_counts().to_dict()}")
    data.groupby(["src", "label"]).size().unstack(0, fill_value=0).to_csv(OUT / "rows_per_class.csv")

    # ---- held-out evaluation, one encoder per flight half ----
    boxes = pd.read_csv(D / "eval_boxes_0139af8c.csv")
    logits = np.load(D / "eval_logits_0139af8c.npy")
    valid = ((boxes[["xmin", "ymin", "xmax", "ymax"]] != 0).all(1)).to_numpy()  # zero-area boxes are eval markers
    boxes, logits = boxes[valid].reset_index(drop=True), logits[valid]
    y = boxes.label.map(cidx).to_numpy()
    fold = fold_of(boxes.flight.fillna(boxes.basename))
    LAMS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]

    def metrics(z, mask):
        pred, yy = z[mask].argmax(1), y[mask]
        return (pred == yy).mean(), pd.Series(pred == yy).groupby(yy).mean().mean()


    prior = np.zeros_like(logits)
    for f in (0, 1):
        print(f"fold {f}: training encoder without fold-{f} BOEM flights", flush=True)
        m = train(data[data.fold != f])
        sel = fold == f
        prior[sel] = log_presence(m, boxes.lat[sel], boxes.lon[sel], doy(boxes.date[sel]))
    np.save(OUT / "eval_log_presence.npy", prior)

    rows = [{"lam": lam, "fold": f, **dict(zip(["box_acc", "macro_acc"], metrics(logits + lam * prior, fold == f)))}
            for lam in LAMS for f in (0, 1)]
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "lam_sweep.csv", index=False)
    lines = [f"arm {ARM}: {len(boxes):,} valid held-out boxes, baseline = 0139af8c logits",
             f"location-only top-1 (encoder alone): box {metrics(prior, np.ones(len(y), bool))[0]:.4f}"]
    tuned = np.zeros_like(logits)
    for f in (0, 1):
        lam = res[res.fold == 1 - f].sort_values("macro_acc").lam.iloc[-1]
        tuned[fold == f] = logits[fold == f] + lam * prior[fold == f]
        b, t = metrics(logits, fold == f), metrics(tuned, fold == f)
        lines.append(f"fold {f}: lam={lam} (tuned on other half) box {b[0]:.4f}->{t[0]:.4f}  macro {b[1]:.4f}->{t[1]:.4f}")
    for region in ["Atlantic", "Gulf"]:
        r = (boxes.region == region).to_numpy()
        b, t = metrics(logits, r), metrics(tuned, r)
        lines.append(f"{region:9s} n={r.sum():6d} box {b[0]:.4f}->{t[0]:.4f}  macro {b[1]:.4f}->{t[1]:.4f}")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- full-data encoder for the visualizations ----
    print("training full encoder for visualizations", flush=True)
    model = train(data)
    torch.save(model.state_dict(), OUT / "sinr_full.pt")


if __name__ == "__main__":
    main(sys.argv[1])
