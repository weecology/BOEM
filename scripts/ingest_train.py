"""Train stage of a batched-ingest chunk: fine-tune the detector and the classifier on every annotation of the survey so far.

Annotations: all CSVs under <annotations>/<survey>/ (every chunk pulled so far); their frames are never deleted, so
they are still on disk. Frames are split 80/20 train/val by a hash of the file name, the same split for both models.

Detector: the Arctic recipe (scripts/arctic_finetune_detector.py on arctic-bowhead). It starts from the chunk's
detector and trains 8 epochs, mixing the survey's 1000 px tiles (positive tiles x10) with 2,000 fresh Gulf training
tiles per epoch to limit forgetting. Survey tiles: one window per cluster of animal boxes, every grid tile holding
only FalsePositive boxes (hard negatives), and one empty grid tile per two hard negatives.
Classifier: starts from the chunk's classifier; species the survey labelled that it lacks are added as new classes.
Train and val are ImageFolders of up to REPLAY_PER_CLASS Gulf crops per class from the production crop set, plus the
survey's crops.

Scores are pooled TP/GT and TP/(TP+FP) at the gate, IoU 0.3, on the survey val tiles and a fixed Gulf val sample,
before and after. Writes <ingest>/<survey>/models/<chunk>/{detector.ckpt, classifier.ckpt, summary.json}.

    PYTHONPATH=. uv run python scripts/ingest_train.py --survey neaq --chunk 20261223_222226
"""
import argparse
import glob
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from deepforest.model import CropModel
from omegaconf import OmegaConf
from PIL import Image
from torchvision.ops import box_iou

from src import classification, detection

REPO = Path(__file__).resolve().parents[1]
INGEST_ROOT = Path("/blue/ewhite/b.weinstein/BOEM/ingest")
ANNOTATIONS = Path("/blue/ewhite/b.weinstein/BOEM/annotations")
GULF = Path("/blue/ewhite/b.weinstein/BOEM/training/crops")
GULF_CROPS = Path("/blue/ewhite/b.weinstein/BOEM/training/classification/crops")
T, IOU, SEED = 1000, 0.3, 20261223
REPLAY_PER_CLASS = 100


def split_of(name: str) -> str:
    return "val" if int(hashlib.md5(name.encode()).hexdigest(), 16) % 5 == 0 else "train"


def survey_annotations(cfg, root: Path) -> pd.DataFrame:
    """Every pulled annotation row of the survey, with the frame's path on disk."""
    df = pd.concat([pd.read_csv(f) for f in glob.glob(str(root / "**" / "*.csv"), recursive=True)])
    df["image_path"] = df.image_path.map(lambda p: Path(str(p)).name)
    ledger = pd.read_csv(INGEST_ROOT / cfg.survey / "ledger.csv")
    local = {Path(p).name: str(Path(cfg.local_root) / p.removeprefix(cfg.src_path.rstrip("/") + "/")) for p in ledger.remote_path}
    df["frame"] = df.image_path.map(local)
    missing = df[df.frame.isna() | ~df.frame.map(lambda f: Path(str(f)).exists())].image_path.unique()
    assert len(missing) == 0, f"annotated frames not on disk: {missing[:5]}"
    df["split"] = df.image_path.map(split_of)
    return df


# ---------------------------------------------------------------- detector tiles

def inside(boxes: pd.DataFrame, x0: int, y0: int) -> np.ndarray:
    """Fraction of each box's area inside the tile at (x0, y0)."""
    w = (np.minimum(boxes.xmax, x0 + T) - np.maximum(boxes.xmin, x0)).clip(0)
    h = (np.minimum(boxes.ymax, y0 + T) - np.maximum(boxes.ymin, y0)).clip(0)
    return (w * h / ((boxes.xmax - boxes.xmin) * (boxes.ymax - boxes.ymin)).clip(1)).to_numpy()


def cut_tiles(ann: pd.DataFrame, out: Path) -> pd.DataFrame:
    """1000 px tiles in the Gulf crops CSV layout (empty tiles as one 0,0,0,0 row)."""
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for frame, g in ann.groupby("frame"):
        g = g[(g.xmax > g.xmin) & (g.ymax > g.ymin)].reset_index(drop=True)
        animals, fps = g[g.label != "FalsePositive"], g[g.label == "FalsePositive"]
        image = Image.open(frame).convert("RGB")
        width, height = image.size
        tiles, covered = [], set()
        for i, a in animals.iterrows():
            if i in covered:
                continue
            x0 = int(np.clip((a.xmin + a.xmax) / 2 - T / 2, 0, width - T))
            y0 = int(np.clip((a.ymin + a.ymax) / 2 - T / 2, 0, height - T))
            f = inside(animals, x0, y0)
            covered |= set(animals.index[f > 0])
            tiles.append(("animal", x0, y0, animals[f >= 0.5]))
        grid = [(x, y) for x in range(0, width - T + 1, T) for y in range(0, height - T + 1, T)]
        neg = [(x, y) for x, y in grid if (inside(fps, x, y) > 0).any() and not (inside(animals, x, y) > 0).any()]
        water = [(x, y) for x, y in grid if not (inside(g, x, y) > 0).any()]
        tiles += [("hard_negative", x, y, None) for x, y in neg]
        k = min(len(water), max(1, len(neg) // 2))
        tiles += [("water", *water[i], None) for i in rng.choice(len(water), k, replace=False)]
        for kind, x0, y0, boxes in tiles:
            name = f"{Path(frame).stem}_{x0}_{y0}.png"
            image.crop((x0, y0, x0 + T, y0 + T)).save(out / "tiles" / name)
            base = dict(image_path=name, frame=frame, kind=kind, split=split_of(Path(frame).name))
            if boxes is None or boxes.empty:
                rows.append(base | dict(xmin=0, ymin=0, xmax=0, ymax=0, empty_image=True))
                continue
            for b in boxes.itertuples():
                rows.append(base | dict(xmin=max(0, b.xmin - x0), ymin=max(0, b.ymin - y0), xmax=min(T, b.xmax - x0),
                                        ymax=min(T, b.ymax - y0), empty_image=False))
    return pd.DataFrame(rows)


def read_tiles(df: pd.DataFrame, root: Path) -> list[tuple[Path, torch.Tensor]]:
    """(tile path, boxes [n,4]) per tile; empty tiles get a [0,4] tensor."""
    out = []
    for path, g in df.groupby("image_path", sort=False):
        g = g[(g.xmax > g.xmin) & (g.ymax > g.ymin)]
        out.append((root / path, torch.tensor(g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(), dtype=torch.float32).reshape(-1, 4)))
    return out


def load_image(path: Path) -> torch.Tensor:
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255


def flip(image: torch.Tensor, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Random horizontal and vertical flips (aerial tiles have no up)."""
    _, h, w = image.shape
    if random.random() < 0.5:
        image, boxes = image.flip(-1), boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([w, 0, w, 0])
    if random.random() < 0.5:
        image, boxes = image.flip(-2), boxes[:, [0, 3, 2, 1]] * torch.tensor([1, -1, 1, -1]) + torch.tensor([0, h, 0, h])
    return image, boxes


@torch.no_grad()
def score(model, tiles, device, gate: float) -> dict:
    """Pooled TP, FP, GT at the gate / IoU 0.3 (greedy one-to-one matching), and FP per empty tile."""
    model.eval()
    tp = fp = gt = fp_empty = n_empty = 0
    for i in range(0, len(tiles), 8):
        block = tiles[i:i + 8]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds = model([load_image(p).to(device) for p, _ in block])
        for (_, truth), pred in zip(block, preds):
            boxes = pred["boxes"][pred["scores"] >= gate].float().cpu()
            gt += len(truth)
            if len(truth) == 0:
                fp, fp_empty, n_empty = fp + len(boxes), fp_empty + len(boxes), n_empty + 1
                continue
            hits = 0
            if len(boxes):
                iou = box_iou(truth, boxes)
                while iou.numel() and iou.max() >= IOU:
                    t, b = divmod(int(iou.argmax()), iou.shape[1])
                    hits += 1
                    iou[t, :], iou[:, b] = -1, -1
            tp, fp = tp + hits, fp + len(boxes) - hits
    return dict(recall=tp / max(gt, 1), precision=tp / max(tp + fp, 1), tp=tp, fp=fp, gt=gt,
                fp_per_empty_tile=fp_empty / max(n_empty, 1), n_tiles=len(tiles))


def train_detector(cfg, init: str, tiles: pd.DataFrame, root: Path, out: Path, a) -> dict:
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    survey_train = read_tiles(tiles[tiles.split == "train"], root)
    survey_val = read_tiles(tiles[tiles.split == "val"], root)
    gulf_train = read_tiles(pd.read_csv(GULF / "train_max_empty_0_10.csv", low_memory=False), GULF)
    gulf_val = random.Random(0).sample(read_tiles(pd.read_csv(GULF / "test_max_empty_0_25.csv", low_memory=False), GULF), 2000)
    sets = {"survey_val": survey_val, "gulf_val": gulf_val}

    m = detection.load(init, score_thresh=0.3)
    model = m.model.to(device)
    history = {"before": {k: score(model, v, device, cfg.gate) for k, v in sets.items()}}
    print("before", history["before"], flush=True)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    epoch_tiles = survey_train + [t for t in survey_train if len(t[1])] * (a.pos_repeat - 1)
    steps = a.epochs * math.ceil((len(epoch_tiles) + a.gulf_per_epoch) / a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    for epoch in range(1, a.epochs + 1):
        model.train()
        pool = epoch_tiles + random.sample(gulf_train, a.gulf_per_epoch)
        random.shuffle(pool)
        for i in range(0, len(pool), a.batch):
            images, targets = [], []
            for path, boxes in pool[i:i + a.batch]:
                image, b = flip(load_image(path), boxes.clone())
                images.append(image.to(device))
                targets.append({"boxes": b.to(device), "labels": torch.zeros(len(b), dtype=torch.int64, device=device)})
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sum(model(images, targets).values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        history[f"epoch{epoch}"] = {k: score(model, v, device, cfg.gate) for k, v in sets.items()}
        print(f"epoch {epoch}", history[f"epoch{epoch}"], flush=True)

    saved = torch.load(init, map_location="cpu", weights_only=False)  # keeps the production dict layout for detection.load
    saved["state_dict"] = m.state_dict()
    saved["finetune"] = {"survey": cfg.survey, "chunk": a.chunk, "init": init, "n_train_tiles": len(survey_train),
                         "n_val_tiles": len(survey_val), **{k: getattr(a, k) for k in ("epochs", "lr", "batch", "gulf_per_epoch", "pos_repeat")}}
    torch.save(saved, out / "detector.ckpt")
    return history


# ---------------------------------------------------------------- classifier

def expand_classes(model, added: list[str]) -> None:
    """Add classes the survey labelled but the classifier lacks (e.g. Eubalaena glacialis for NEAQ). The new head
    keeps every old class's weights, re-indexed into the sorted class order that ImageFolder uses; new rows start fresh."""
    old_dict, old_state = dict(model.label_dict), model.model.state_dict()
    new_dict = {c: i for i, c in enumerate(sorted([*old_dict, *added]))}
    model.create_model(len(new_dict))
    state = model.model.state_dict()
    for k, v in old_state.items():
        if not k.startswith("fc."):
            state[k] = v
    for c, i in old_dict.items():
        state["fc.weight"][new_dict[c]] = old_state["fc.weight"][i]
        state["fc.bias"][new_dict[c]] = old_state["fc.bias"][i]
    model.model.load_state_dict(state)
    model.label_dict, model.numeric_to_label_dict = new_dict, {i: c for c, i in new_dict.items()}
    print(f"classifier: added {added} -> {len(new_dict)} classes", flush=True)


def train_classifier(init: str, replay_run: str, ann: pd.DataFrame, out: Path, a) -> dict:
    model = CropModel.load_from_checkpoint(init)
    crops = classification.filter_annotations(ann)
    added = sorted(set(crops.label) - set(model.label_dict))
    if added:
        expand_classes(model, added)
    classes = sorted(model.label_dict)
    rng = random.Random(SEED)
    for split in ("train", "val"):
        root = out / "classifier_crops" / split
        for label in classes:  # every class in both splits, or ImageFolder's class indices shift
            (root / label).mkdir(parents=True, exist_ok=True)
            src = sorted((GULF_CROPS / split / "buffer_30" / replay_run / label).glob("*.png"))
            for p in rng.sample(src, min(REPLAY_PER_CLASS, len(src))):
                link = root / label / f"gulf_{p.name}"
                if not link.exists():
                    link.symlink_to(p)
        part = crops[crops.split == split]
        for folder, g in part.groupby(part.frame.map(lambda f: str(Path(f).parent))):
            classification.preprocess_images(model, g, root_dir=folder, save_dir=str(root), expand_pixels=30)
    model.load_from_disk(train_dir=str(out / "classifier_crops" / "train"), val_dir=str(out / "classifier_crops" / "val"))
    assert model.label_dict == model.train_ds.class_to_idx == model.val_ds.class_to_idx
    classification.train(model, max_epochs=a.classifier_epochs, workers=4)
    model.trainer.save_checkpoint(out / "classifier.ckpt")
    return {"survey_crops": crops.groupby("split").size().to_dict(), "added_classes": added,
            "val_metrics": {k: float(v) for k, v in model.trainer.callback_metrics.items()}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--survey", required=True)
    p.add_argument("--chunk", required=True)
    p.add_argument("--detector", required=True, help="checkpoint to start from (the chunk's detector)")
    p.add_argument("--classifier", required=True, help="checkpoint to start from (the chunk's classifier)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gulf-per-epoch", type=int, default=2000)
    p.add_argument("--pos-repeat", type=int, default=10)
    p.add_argument("--classifier-epochs", type=int, default=5)
    p.add_argument("--annotations", type=Path, help="annotation CSV root (default: <annotations>/<survey>; a test set for smoke runs)")
    a = p.parse_args()
    cfg = OmegaConf.load(REPO / "boem_conf" / "surveys" / f"{a.survey}.yaml")
    out = INGEST_ROOT / a.survey / "models" / a.chunk
    out.mkdir(parents=True, exist_ok=True)

    ann = survey_annotations(cfg, a.annotations or ANNOTATIONS / cfg.survey)
    boxes = ann[~ann.label.isin([0, "0"])]
    print(f"{ann.image_path.nunique()} annotated frames, {len(boxes)} boxes "
          f"({(boxes.label == 'FalsePositive').sum()} FalsePositive)", flush=True)
    tiles = cut_tiles(boxes, out / "detector_tiles")
    tiles.to_csv(out / "detector_tiles" / "tiles.csv", index=False)
    print(tiles.drop_duplicates("image_path").groupby(["split", "kind"]).size().unstack(fill_value=0), flush=True)

    summary = {"detector_init": a.detector, "classifier_init": a.classifier, "frames": int(ann.image_path.nunique())}
    summary["detector"] = train_detector(cfg, a.detector, tiles, out / "detector_tiles" / "tiles", out, a)
    # Gulf replay crops are filed under the production run that trained on them, whatever the chunk starts from.
    summary["classifier"] = train_classifier(a.classifier, Path(cfg.classifier).stem, boxes, out, a)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("wrote", out / "detector.ckpt", out / "classifier.ckpt", flush=True)


if __name__ == "__main__":
    main()
