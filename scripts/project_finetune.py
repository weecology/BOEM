"""Project training: fine-tune the shared detector and classifier on one actively learned project's labels.

    sbatch slurm/submit_project_finetune.sh arctic round_1

Labels are all of the project's Train and Review downloads. Its holdout flights and Test frames are never trained on;
80% of the remaining frames train and 20% (by a hash of the file name) are validation; the classifier trains on all
of them if the project has Test boxes to score. Every run starts from the
shared models (the Gulf config's checkpoints), not from the project's previous fine-tune, and mixes in Gulf data so
the model does not forget it.

Both models are scored before and after: pooled TP/GT and TP/(TP+FP) at the gate, IoU 0.3, on the project's
validation tiles, its Test frames and a fixed Gulf validation sample. Output, never overwritten:
<project.root>/models/<run>/{detector.ckpt, classifier.ckpt, summary.json}. Nothing is promoted: to use the models,
set detection_model.checkpoint, classification_model.checkpoint and classification_model.temperature in
boem_conf/project/<project>.yaml.

For a new general detector from every project's labels, use combined training (scripts/prepare_USGS.py, then
scripts/USGS_backbone.py).
"""
import argparse
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from deepforest.model import CropModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou, nms

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import detection  # noqa: E402
from src.annotators import read_label_studio_csvs  # noqa: E402
from src.data_processing import is_blacklisted_label  # noqa: E402
from src.label_studio import load_project_config  # noqa: E402
from src.project_labels import annotation_csvs, flight_of, frame_index  # noqa: E402

GULF_TILES = Path("/blue/ewhite/b.weinstein/BOEM/training/crops")
GULF_CROPS = Path("/blue/ewhite/b.weinstein/BOEM/training/classification/crops")
TILE, IOU, SEED = 1000, 0.3, 20261226
XY = ["xmin", "ymin", "xmax", "ymax"]
Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------- labels

def labels(cfg, *instances: str) -> pd.DataFrame:
    """Newest human labels per frame (empty frames as one 0,0,0,0 row), with `flight` and `frame` (path on disk)."""
    csvs = annotation_csvs(cfg, *instances)
    if not csvs:
        return pd.DataFrame(columns=["image_path", *XY, "label", "flight", "frame"])
    df = read_label_studio_csvs(csvs)
    df["image_path"] = df.image_path.map(lambda p: Path(str(p)).name)
    flights = {Path(p).name: flight_of(f) for f in csvs for p in pd.read_csv(f).image_path.unique()}
    df["flight"] = df.image_path.map(flights)
    on_disk = {f: frame_index(cfg.project.root, f) for f in df.flight.unique()}
    df["frame"] = [on_disk[f].get(p) for f, p in zip(df.flight, df.image_path)]
    missing = df[df.frame.isna()].image_path.unique()
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} labelled frames not on disk, e.g. {missing[:3]}")
    return df


def split_labels(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train and val labels with a `split` column, Test labels). Holdout flights and Test frames are only in Test."""
    test = labels(cfg, "validation")
    df = labels(cfg, "train", "review")
    held_out = df.flight.isin(cfg.project.holdout_flights) | df.image_path.isin(test.image_path)
    print(f"left out {df[held_out].image_path.nunique()} Train/Review frames that are in holdout flights or Test")
    df = df[~held_out].reset_index(drop=True)
    df["split"] = df.image_path.map(lambda n: "val" if int(hashlib.md5(n.encode()).hexdigest(), 16) % 5 == 0 else "train")
    return df, test


def boxes_of(df: pd.DataFrame, animals: bool = True) -> pd.DataFrame:
    """Rows with a real box: animals, or the rejected and non-animal ones."""
    df = df[(df.xmax > df.xmin) & (df.ymax > df.ymin)]
    return df[df.label.map(is_blacklisted_label) != animals].reset_index(drop=True)


# ---------------------------------------------------------------- detector

def inside(boxes: pd.DataFrame, x0: int, y0: int) -> np.ndarray:
    """Fraction of each box's area inside the tile at (x0, y0)."""
    w = (np.minimum(boxes.xmax, x0 + TILE) - np.maximum(boxes.xmin, x0)).clip(0)
    h = (np.minimum(boxes.ymax, y0 + TILE) - np.maximum(boxes.ymin, y0)).clip(0)
    return (w * h / ((boxes.xmax - boxes.xmin) * (boxes.ymax - boxes.ymin))).to_numpy()


def grid(width: int, height: int) -> list[tuple[int, int]]:
    """Tile corners covering a frame; the last row and column are shifted back to stay inside it."""
    xs, ys = ([*range(0, max(n - TILE, 0), TILE), max(n - TILE, 0)] for n in (width, height))
    return [(x, y) for x in xs for y in ys]


def cut_tiles(df: pd.DataFrame, out: Path) -> dict[str, list]:
    """{split: [(tile path, boxes)]}: one tile per cluster of animals, every tile with only rejected boxes (hard
    negatives), and one empty tile per two of those (at least one per frame)."""
    out.mkdir(parents=True)
    rng = np.random.default_rng(SEED)
    tiles = {"train": [], "val": []}
    for (frame, split), g in df.groupby(["frame", "split"]):
        animals, rejected = boxes_of(g), boxes_of(g, animals=False)
        image = Image.open(frame).convert("RGB")
        width, height = image.size
        corners, covered = [], set()
        for i, a in animals.iterrows():
            if i not in covered:
                x0 = int(np.clip((a.xmin + a.xmax - TILE) / 2, 0, max(width - TILE, 0)))
                y0 = int(np.clip((a.ymin + a.ymax - TILE) / 2, 0, max(height - TILE, 0)))
                covered |= {i, *animals.index[inside(animals, x0, y0) > 0]}
                corners.append((x0, y0))
        free = [c for c in grid(width, height) if not (inside(animals, *c) > 0).any()]
        negative = [c for c in free if (inside(rejected, *c) > 0).any()]
        water = [c for c in free if c not in negative]
        picked = rng.choice(len(water), min(len(water), max(1, len(negative) // 2)), replace=False)
        for x0, y0 in [*corners, *negative, *(water[i] for i in picked)]:
            path = out / f"{Path(frame).stem}_{x0}_{y0}.png"
            image.crop((x0, y0, x0 + TILE, y0 + TILE)).save(path)
            b = animals.loc[inside(animals, x0, y0) >= 0.5, XY].to_numpy(float) - [x0, y0, x0, y0]
            tiles[split].append((path, torch.tensor(b.clip(0, TILE), dtype=torch.float32).reshape(-1, 4)))
    return tiles


def gulf_tiles(csv: str) -> list[tuple[Path, torch.Tensor]]:
    df = pd.read_csv(GULF_TILES / csv, low_memory=False, usecols=["image_path", *XY, "empty_image", "flight"])
    boxes = {p: g[XY].to_numpy(float) for p, g in df[~df.empty_image].groupby("image_path")}
    none = np.zeros((0, 4))
    return [(GULF_TILES / p, torch.tensor(boxes.get(p, none), dtype=torch.float32)) for p in df.image_path.unique()]


def to_tensor(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255


class Tiles(Dataset):
    """(image, boxes) of each tile, randomly flipped for training (aerial tiles have no up)."""

    def __init__(self, tiles: list, augment: bool = False):
        self.tiles, self.augment = tiles, augment

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, boxes = to_tensor(Image.open(self.tiles[i][0])), self.tiles[i][1].clone()
        _, h, w = image.shape
        if self.augment and random.random() < 0.5:
            image, boxes = image.flip(-1), boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([w, 0, w, 0])
        if self.augment and random.random() < 0.5:
            image, boxes = image.flip(-2), boxes[:, [0, 3, 2, 1]] * torch.tensor([1, -1, 1, -1]) + torch.tensor([0, h, 0, h])
        return image, boxes


class Frames(Dataset):
    """(all grid tiles, their corners, animal boxes) of every frame with an animal and n_empty of the others."""

    def __init__(self, df: pd.DataFrame, n_empty: int):
        frames = [(frame, boxes_of(g)[XY].to_numpy(float)) for frame, g in df.groupby("frame")]
        empty = [f for f in frames if not len(f[1])]
        self.frames = [f for f in frames if len(f[1])] + random.Random(0).sample(empty, min(n_empty, len(empty)))

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frame, boxes = self.frames[i]
        image = to_tensor(Image.open(frame))
        corners = grid(image.shape[2], image.shape[1])
        tiles = torch.stack([image[:, y : y + TILE, x : x + TILE] for x, y in corners])
        return tiles, torch.tensor(corners), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def loader(data: Dataset, workers: int, **kwargs) -> DataLoader:
    return DataLoader(data, num_workers=workers, collate_fn=lambda b: tuple(zip(*b)), **kwargs)


@torch.no_grad()
def predict(model, images, gate: float) -> list[tuple[torch.Tensor, torch.Tensor]]:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        preds = model([x.cuda(non_blocking=True) for x in images])
    return [(p["boxes"][keep].float().cpu(), p["scores"][keep].float().cpu())
            for p in preds for keep in [p["scores"] >= gate]]


def matches(truth: torch.Tensor, boxes: torch.Tensor) -> int:
    """Greedy one-to-one matches at IOU."""
    hits = 0
    iou = box_iou(truth, boxes)
    while iou.numel() and iou.max() >= IOU:
        t, b = divmod(int(iou.argmax()), iou.shape[1])
        iou[t, :], iou[:, b] = -1, -1
        hits += 1
    return hits


def pooled(results: list[tuple[int, int, int]]) -> dict:
    """Metrics from (matches, predictions, truths) per tile or frame."""
    tp, n_pred, gt = (sum(c) for c in zip(*results))
    empty = [n for _, n, t in results if t == 0]
    return {"recall": tp / gt if gt else None, "precision": tp / n_pred if n_pred else None, "tp": tp, "fp": n_pred - tp,
            "gt": gt, "n": len(results), "fp_per_empty": sum(empty) / len(empty) if empty else None}


def score_tiles(model, tiles: list, gate: float, workers: int) -> dict:
    results = [(matches(truth, boxes), len(boxes), len(truth))
               for images, truths in loader(Tiles(tiles), workers, batch_size=8)
               for truth, (boxes, _) in zip(truths, predict(model, images, gate))]
    return pooled(results)


def score_frames(model, test: Frames, gate: float, workers: int) -> dict:
    results = []
    for (tiles,), (corners,), (truth,) in loader(test, workers, batch_size=1):
        found = [r for i in range(0, len(tiles), 8) for r in predict(model, tiles[i : i + 8], gate)]
        boxes = torch.cat([b + corner.repeat(2) for (b, _), corner in zip(found, corners)])
        boxes = boxes[nms(boxes, torch.cat([s for _, s in found]), IOU)]
        results.append((matches(truth, boxes), len(boxes), len(truth)))
    return pooled(results)


def finetune_detector(init: str, gate: float, df: pd.DataFrame, test: pd.DataFrame, out: Path, a) -> dict:
    tiles = cut_tiles(df, out / "tiles")
    n = {s: (len(t), sum(len(b) > 0 for _, b in t)) for s, t in tiles.items()}
    print(f"tiles (all, with animals): {n}", flush=True)
    gulf_train = gulf_tiles("train_max_empty_0_10.csv")
    gulf_val = random.Random(0).sample(gulf_tiles("test_max_empty_0_25.csv"), a.gulf_val)

    m = detection.load(init, score_thresh=0.3)
    model = m.model.cuda()

    def evaluate(when: str, with_test: bool) -> dict:
        model.eval()
        result = {name: score_tiles(model, t, gate, a.workers) for name, t in (("val", tiles["val"]), ("gulf_val", gulf_val)) if t}
        if with_test and len(test):
            result["test"] = score_frames(model, Frames(test, a.test_empty), gate, a.workers)
        print(when, json.dumps(result), flush=True)
        return result

    history = {"before": evaluate("before", with_test=True)}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    project = tiles["train"] + [t for t in tiles["train"] if len(t[1])] * (a.pos_repeat - 1)
    steps = a.epochs * math.ceil((len(project) + a.gulf_per_epoch) / a.batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    for epoch in range(1, a.epochs + 1):
        model.train()
        epoch_tiles = Tiles(project + random.sample(gulf_train, a.gulf_per_epoch), augment=True)
        for images, boxes in loader(epoch_tiles, a.workers, batch_size=a.batch, shuffle=True):
            targets = [{"boxes": b.cuda(), "labels": torch.zeros(len(b), dtype=torch.int64, device="cuda")} for b in boxes]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sum(model([x.cuda(non_blocking=True) for x in images], targets).values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            schedule.step()
        history[f"epoch{epoch}"] = evaluate(f"epoch{epoch}", with_test=epoch == a.epochs)

    saved = torch.load(init, map_location="cpu", weights_only=False)  # detection.load needs the same layout
    saved["state_dict"] = m.state_dict()
    saved["finetune"] = {"init": init, **vars(a)}
    torch.save(saved, out / "detector.ckpt")
    return history


# ---------------------------------------------------------------- classifier

def taxonomy_paths() -> dict[str, list[str]]:
    """Every taxon -> its path from the root. The Arctic tree holds every Gulf taxon and more."""
    paths = {"Columba livia": ["Aves", "Columba livia"]}  # a production class the taxonomy lacks

    def visit(node: dict, parents: list[str]) -> None:
        paths[node["alias"]] = [*parents, node["alias"]]
        for child in node["children"]:
            visit(child, paths[node["alias"]])

    for item in json.loads((REPO / "arctic_taxonomy.json").read_text())["items"]:
        visit(item, [])
    return paths


def taxon_masks(classes: list[str], paths: dict) -> dict[str, torch.Tensor]:
    """Taxon -> which classes fall under it, for every taxon that covers a class ("Chelonioidea sp" is the taxon
    "Chelonioidea")."""
    under = [set(paths[c.removesuffix(" sp")]) for c in classes]
    return {t: torch.tensor([t in u for u in under]) for t in set().union(*under)}


def crop_boxes(model: CropModel, df: pd.DataFrame, expand: int = 30) -> list[Image.Image]:
    """Square crop of each box plus context, as the production crops were cut."""
    crops = {}
    for frame, g in df.groupby("frame"):
        image = Image.open(frame).convert("RGB")
        for i, (x0, y0, x1, y1) in zip(g.index, g[XY].to_numpy(float)):
            box = [max(0, x0 - expand), max(0, y0 - expand), min(image.width, x1 + expand), min(image.height, y1 + expand)]
            crops[i] = image.crop([int(v) for v in model.expand_bbox_to_square(box, *image.size)])
    return [crops[i] for i in df.index]


class Crops(Dataset):
    """(crop, mask of the classes its label allows); a crop is an image or a png path."""

    def __init__(self, items: list, transform):
        self.items, self.transform = items, transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        crop, mask = self.items[i]
        return self.transform(crop if isinstance(crop, Image.Image) else Image.open(crop).convert("RGB")), mask


def add_classes(model: CropModel, added: list[str]) -> None:
    """Append classes to the head; existing classes keep their index and weights."""
    old, n = copy.deepcopy(model.model.state_dict()), len(model.label_dict)
    model.create_model(n + len(added))
    state = model.model.state_dict()
    state.update({k: v for k, v in old.items() if not k.startswith("fc.")})
    state["fc.weight"][:n], state["fc.bias"][:n] = old["fc.weight"], old["fc.bias"]
    model.model.load_state_dict(state)
    model.label_dict = {**model.label_dict, **{c: n + i for i, c in enumerate(added)}}
    model.numeric_to_label_dict = {i: c for c, i in model.label_dict.items()}


@torch.no_grad()
def logits_of(model: CropModel, items: list, workers: int) -> torch.Tensor:
    model.eval()
    data = DataLoader(Crops(items, model.get_transform(augmentations=None)), batch_size=128, num_workers=workers)
    return torch.cat([model(x.cuda()).float().cpu() for x, _ in data])


def agreement(logits: torch.Tensor, df: pd.DataFrame, classes: list[str], paths: dict) -> dict:
    """{label: [boxes whose top class is the label or below it, boxes]}. A label no class covers counts as wrong."""
    top = [classes[i].removesuffix(" sp") for i in logits.argmax(1)]
    right = pd.Series([label in paths[t] for label, t in zip(df.label, top)], dtype=int)
    return {label: [int(v.sum()), len(v)] for label, v in right.groupby(df.label.to_numpy())}


def finetune_classifier(init: str, init_temperature: float, df: pd.DataFrame, test: pd.DataFrame, out: Path, a) -> dict:
    base = CropModel.load_from_checkpoint(init, map_location="cuda")
    model = CropModel.load_from_checkpoint(init, map_location="cuda")
    paths = taxonomy_paths()

    def usable(d: pd.DataFrame) -> pd.DataFrame:
        d = boxes_of(d)
        known = d.label.isin(paths)
        if (~known).any():
            print(f"not in the taxonomy, not used: {d[~known].label.value_counts().to_dict()}")
        return d[known].reset_index(drop=True)

    # Rare species have a handful of boxes, so none are set aside for validation when Test frames can judge the model.
    has_test = len(boxes_of(test)) > 0
    sets = {"train": usable(df if has_test else df[df.split == "train"]),
            "val": usable(df[df.split == "val"] if not has_test else df[:0]), "test": usable(test)}
    counts = sets["train"].label.value_counts()
    added = sorted(t for t in counts[counts >= a.min_new].index if " " in t and t not in model.label_dict)
    if added:
        add_classes(model, added)
    model.cuda()
    classes = sorted(model.label_dict, key=model.label_dict.get)
    masks = taxon_masks(classes, paths)
    used = sets["train"][sets["train"].label.isin(masks)]
    print(f"added {added}; training labels {used.label.value_counts().to_dict()}; no class for "
          f"{sets['train'][~sets['train'].label.isin(masks)].label.value_counts().to_dict()}", flush=True)
    # A label above species ("Laridae") trains as "one of the species below it", so no label is wasted.
    project = {t: [(c, masks[t]) for c in crop_boxes(model, g)] for t, g in used.groupby("label")}
    onehot = dict(zip(classes, torch.eye(len(classes), dtype=torch.bool)))
    gulf = {s: {c: [(p, onehot[c]) for p in sorted((GULF_CROPS / s / "buffer_30" / Path(init).stem / c).glob("*.png"))]
                for c in base.label_dict} for s in ("train", "val")}
    if not any(gulf["train"].values()) or not any(gulf["val"].values()):
        raise FileNotFoundError(f"no Gulf crops of {Path(init).stem} under {GULF_CROPS}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.classifier_lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.classifier_epochs)
    for epoch in range(a.classifier_epochs):
        items = [x for v in gulf["train"].values() for x in random.sample(v, min(a.per_label, len(v)))]
        for v in project.values():
            k = min(a.per_label, 10 * len(v))
            items += random.sample(v, k) if k <= len(v) else random.choices(v, k=k)
        model.train()
        for x, mask in DataLoader(Crops(items, model.get_transform(augmentations=["HorizontalFlip"])), batch_size=64,
                                  shuffle=True, num_workers=a.workers, drop_last=True):
            logp = model(x.cuda()).log_softmax(1).masked_fill(~mask.cuda(), float("-inf"))
            loss = -logp.logsumexp(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        print(f"classifier epoch {epoch}: {len(items)} crops, last loss {loss.item():.3f}", flush=True)

    val = [x for v in gulf["val"].values() for x in v]
    truth = torch.tensor([base.label_dict[c] for c, v in gulf["val"].items() for _ in v])
    logits = {"before": logits_of(base, val, a.workers), "after": logits_of(model, val, a.workers)}
    temperatures = torch.arange(0.5, 8, 0.05)
    nll = torch.stack([torch.nn.functional.cross_entropy(logits["after"] / t, truth) for t in temperatures])
    summary = {"added_classes": added, "temperature": round(float(temperatures[nll.argmin()]), 2),
               "temperature_before": init_temperature,
               "gulf_val_accuracy": {k: (v.argmax(1) == truth).float().mean().item() for k, v in logits.items()}}
    base_classes = sorted(base.label_dict, key=base.label_dict.get)
    for name in ("val", "test"):
        if len(sets[name]):
            items = [(c, 0) for c in crop_boxes(model, sets[name])]
            summary[name] = {when: agreement(logits_of(net, items, a.workers), sets[name], names, paths)
                             for when, net, names in (("before", base, base_classes), ("after", model, classes))}
    saved = torch.load(init, map_location="cpu", weights_only=False)
    saved.update(state_dict=model.cpu().state_dict(), label_dict=model.label_dict, optimizer_states=[], lr_schedulers=[], callbacks={})
    torch.save(saved, out / "classifier.ckpt")
    print("classifier", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project")
    p.add_argument("run", help="output folder name under <project.root>/models/")
    p.add_argument("--only", choices=["detector", "classifier"], help="default: both")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gulf-per-epoch", type=int, default=2000, help="fresh Gulf training tiles mixed into each epoch")
    p.add_argument("--gulf-val", type=int, default=2000, help="fixed Gulf validation tiles that measure forgetting")
    p.add_argument("--test-empty", type=int, default=200, help="empty Test frames scored, besides every frame with an animal")
    p.add_argument("--pos-repeat", type=int, default=10, help="times each project tile with animals appears per epoch")
    p.add_argument("--classifier-epochs", type=int, default=8)
    p.add_argument("--classifier-lr", type=float, default=1e-4)
    p.add_argument("--per-label", type=int, default=100, help="crops per class per epoch, Gulf and project each")
    p.add_argument("--min-new", type=int, default=5, help="training boxes a species needs to become a new class")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path, help="default: <project.root>/models")
    a = p.parse_args()
    if a.project == "gulf":
        sys.exit("Gulf labels are nearly all of the combined set: use combined training (scripts/prepare_USGS.py).")
    random.seed(SEED)
    torch.manual_seed(SEED)

    cfg, shared = load_project_config(a.project), load_project_config("gulf")
    out = (a.out or Path(cfg.project.root) / "models") / a.run
    df, test = split_labels(cfg)
    print(f"{a.project}: frames {df.groupby('split').image_path.nunique().to_dict()}, Test {test.image_path.nunique()}; "
          f"boxes {boxes_of(df).groupby('split').size().to_dict()}, Test {len(boxes_of(test))}", flush=True)
    out.mkdir(parents=True)
    a.out = str(out)
    summary = {"args": vars(a)}
    if a.only != "classifier":
        summary["detector"] = finetune_detector(shared.detection_model.checkpoint, shared.predict.min_score, df, test, out, a)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        torch.cuda.empty_cache()
    if a.only != "detector":
        model = shared.classification_model
        summary["classifier"] = finetune_classifier(model.checkpoint, model.temperature, df, test, out, a)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
