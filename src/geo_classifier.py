"""Location- and season-aware crop classifier (experiments E9-E11, see GEO_TRANSFER_PLAN.md).

`GeoCropModel` adds a location term to DeepForest's CropModel without changing DeepForest:

    logits = image_logits + log sigmoid(head(encoder(lat, lon, day of year)))

The location term has the form of a species-range prior, so it can come from outside data (GBIF), from our labels, or
be absent. A crop without a location (NaN) gets a zero term: the image model alone.
"""
import numpy as np
import torch
from deepforest.model import CropModel
from torch import nn

LAT, LON = (24.0, 75.0), (-170.0, -60.0)
# Where the encoder is trained: (lat range, lon range) of the Atlantic/Gulf and the Alaskan Arctic.
BOXES = [((24.0, 47.0), (-100.0, -60.0)), ((66.0, 75.0), (-170.0, -130.0))]
FREQS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)  # finest wavelength ~3 deg latitude, ~7 deg longitude


def location_features(loc: torch.Tensor) -> torch.Tensor:
    """(n, 3) lat, lon, day of year -> multi-frequency Fourier features, circular in day of year."""
    y = (loc[:, :1] - sum(LAT) / 2) / ((LAT[1] - LAT[0]) / 2)
    x = (loc[:, 1:2] - sum(LON) / 2) / ((LON[1] - LON[0]) / 2)
    t = 2 * torch.pi * (loc[:, 2:3] - 1) / 365.0
    f = torch.tensor(FREQS, device=loc.device) * torch.pi / 2
    return torch.cat([g(v * f) for v in (x, y) for g in (torch.sin, torch.cos)]
                     + [torch.sin(t), torch.cos(t), torch.sin(2 * t), torch.cos(2 * t)], 1)


class ResBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, d), nn.ReLU())

    def forward(self, x):
        return x + self.net(x)


class LocationEncoder(nn.Module):
    """SINR (Cole et al. 2023): location -> embedding -> per-class presence logit. Head rows are species embeddings."""

    def __init__(self, num_classes: int, d: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4 * len(FREQS) + 4, d), nn.ReLU(), *[ResBlock(d) for _ in range(4)])
        self.head = nn.Linear(d, num_classes)

    def forward(self, loc):
        return self.head(self.encoder(location_features(loc)))


def fit_presence(loc: torch.Tensor, y: torch.Tensor, source: np.ndarray, num_classes: int, epochs: int = 30,
                 pos_weight: float = 16.0, batch: int = 1024) -> LocationEncoder:
    """Presence-only training, "assume negative, full": the observed class is positive, every other class there is a
    weak negative, and every class is negative at a random place and day. Each source gets the same total weight."""
    model = LocationEncoder(num_classes).to(loc.device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    _, inverse, counts = np.unique(source, return_inverse=True, return_counts=True)
    weight = torch.as_tensor(1.0 / counts[inverse], dtype=torch.float64)
    steps = len(y) // batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    area = torch.tensor([(a[1] - a[0]) * (o[1] - o[0]) for a, o in BOXES])
    low = torch.tensor([[a[0], o[0], 1.0] for a, o in BOXES], device=loc.device)
    high = torch.tensor([[a[1], o[1], 366.0] for a, o in BOXES], device=loc.device)
    model.train()
    for _ in range(epochs):
        # inverse-CDF draw: torch.multinomial is limited to 2^24 categories and slow for this many draws
        order = torch.searchsorted(weight.cumsum(0) / weight.sum(), torch.rand(steps * batch, dtype=torch.float64))
        order = order.clamp(max=len(y) - 1).to(loc.device)
        for idx in order.split(batch):
            box = torch.multinomial(area, batch, replacement=True).to(loc.device)
            random = low[box] + torch.rand(batch, 3, device=loc.device) * (high[box] - low[box])
            p_obs, p_rand = torch.sigmoid(model(torch.cat([loc[idx], random]))).split(batch)
            here = nn.functional.one_hot(y[idx], num_classes).bool()
            absent = torch.log1p(-p_obs.clamp(max=1 - 1e-5)).masked_fill(here, 0).sum(1)
            loss = (-pos_weight * torch.log(p_obs[here].clamp(min=1e-5)) - absent
                    - torch.log1p(-p_rand.clamp(max=1 - 1e-5)).sum(1)).mean() / num_classes
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    return model.eval()


class GeoCropModel(CropModel):
    """CropModel plus an optional location term.

    geo: "none" (image only), "learned" (encoder trained from our labels), or "pretrained" (GBIF encoder, frozen; only
    its head, the species embeddings, is trained with the image model). Location is hidden for `location_dropout` of
    the training crops, so the image model also has to work alone.
    """

    def __init__(self, geo: str = "none", location_dropout: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.geo, self.location_dropout = geo, location_dropout
        self.location = None

    def create_model(self, num_classes: int, architecture: str | None = None):
        super().create_model(num_classes, architecture)
        if self.geo != "none":
            self.location = LocationEncoder(num_classes)
            if self.geo == "pretrained":
                self.location.encoder.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.geo == "pretrained" and self.location is not None:
            self.location.encoder.eval()  # no dropout in the frozen part
        return self

    def location_logits(self, loc: torch.Tensor) -> torch.Tensor:
        known = ~loc.isnan().any(1, keepdim=True)
        if self.training:
            known &= torch.rand_like(known, dtype=torch.float32) >= self.location_dropout
        return nn.functional.logsigmoid(self.location(loc.nan_to_num())) * known

    def forward(self, x, loc=None):
        logits = super().forward(x)
        return logits if self.location is None or loc is None else logits + self.location_logits(loc)
