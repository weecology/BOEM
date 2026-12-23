"""Fine-tune the production detector (v1.1.0, e2bc547c) on Arctic tiles, and score it before and after.

A plain torch loop rather than DeepForest's trainer, because `preprocess_and_train` and the
DeepForest dataset drop empty tiles, and here the empty tiles (ice hard negatives) are the point.
Each epoch mixes the Arctic train tiles with a fresh sample of Gulf training tiles, to limit forgetting.

Scores are pooled TP/GT and TP/(TP+FP) at the 0.65 gate, IoU 0.3, never DeepForest's per-tile
box_recall. Three sets: Arctic val (same labeler as train), Arctic negatives (ice false positives per
tile), and a fixed Gulf validation sample (forgetting). The checkpoint keeps e2bc547c's dict layout,
so `src.detection.load` reloads it with its small anchors and 1000 px input size.

    uv run python scripts/arctic_finetune_detector.py --data ARM_DIR --tag arm-D-llm
"""
import argparse
import json
import math
import random
from pathlib import Path

import comet_ml
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.ops import box_iou

from src import detection

CKPT = "/blue/ewhite/b.weinstein/BOEM/training/checkpoints/small_objects/anchors_birdinit/e2bc547c610a4154b8dfd19cda35de5f/epoch14-val_cls0.0677.ckpt"
GULF = Path("/blue/ewhite/b.weinstein/BOEM/training/crops")
GATE, IOU = 0.65, 0.3


def read_tiles(csv: Path, root: Path) -> list[tuple[Path, torch.Tensor, str]]:
    """(tile path, boxes [n,4], kind) per tile; empty tiles get a [0,4] box tensor."""
    df = pd.read_csv(csv, low_memory=False)
    if "kind" not in df:
        df["kind"] = np.where(df.empty_image.astype(bool), "empty", "animal")
    out = []
    for path, g in df.groupby("image_path", sort=False):
        kind = g.kind.iloc[0]
        g = g[(g.xmax > g.xmin) & (g.ymax > g.ymin)]
        boxes = torch.tensor(g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(), dtype=torch.float32).reshape(-1, 4)
        out.append((root / path, boxes, kind))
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
def score(model, tiles, device, batch: int = 8) -> dict:
    """Pooled TP, FP, GT at GATE / IOU, overall and on tiles without labels."""
    model.eval()
    tp = fp = gt = fp_empty = n_empty = 0
    for i in range(0, len(tiles), batch):
        chunk = tiles[i : i + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds = model([load_image(p).to(device) for p, _, _ in chunk])
        for (_, truth, _), pred in zip(chunk, preds):
            boxes = pred["boxes"][pred["scores"] >= GATE].float().cpu()
            gt += len(truth)
            if len(truth) == 0:
                fp += len(boxes)
                fp_empty += len(boxes)
                n_empty += 1
                continue
            hits = 0
            if len(boxes):
                iou = box_iou(truth, boxes)
                while iou.numel() and iou.max() >= IOU:  # greedy one-to-one matching
                    t, b = divmod(int(iou.argmax()), iou.shape[1])
                    hits += 1
                    iou[t, :], iou[:, b] = -1, -1
            tp += hits
            fp += len(boxes) - hits
    return dict(recall=tp / max(gt, 1), precision=tp / max(tp + fp, 1), tp=tp, fp=fp, gt=gt,
                fp_per_empty_tile=fp_empty / max(n_empty, 1), n_tiles=len(tiles), n_empty=n_empty)


def evaluate(model, sets, device, exp, step: int) -> dict:
    out = {name: score(model, tiles, device) for name, tiles in sets.items()}
    for name, metrics in out.items():
        exp.log_metrics({f"{name}_{k}": v for k, v in metrics.items()}, step=step)
        print(step, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="dir with train.csv, val.csv and tiles/")
    p.add_argument("--tag", required=True)
    p.add_argument("--init", default=CKPT, help="checkpoint to start from (default: production e2bc547c)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gulf-per-epoch", type=int, default=2000, help="Gulf train tiles mixed into each epoch; -1 = all of them")
    p.add_argument("--arctic-share", type=float, help="Arctic share of each epoch, drawn with replacement (default: each tile once, positives x pos-repeat)")
    p.add_argument("--gulf-val", type=int, default=2000, help="fixed Gulf validation tiles for forgetting")
    p.add_argument("--seed", type=int, default=20261212, help="shuffling, Gulf replay sample and flips; vary for replicates")
    p.add_argument("--pos-repeat", type=int, default=10, help="times each Arctic tile with labels appears per epoch")
    p.add_argument("--freeze-backbone", action="store_true", help="freeze backbone.model (DINOv3 ViT); train FPN + heads only")
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    arctic_train = read_tiles(args.data / "train.csv", args.data / "tiles")
    arctic_val = read_tiles(args.data / "val.csv", args.data / "tiles")
    gulf_train = read_tiles(GULF / "train_max_empty_0_10.csv", GULF)
    gulf_val = random.Random(0).sample(read_tiles(GULF / "test_max_empty_0_25.csv", GULF), args.gulf_val)
    sets = {"arctic_val": arctic_val, "arctic_val_negatives": [t for t in arctic_val if len(t[1]) == 0],
            "gulf_val": gulf_val}

    m = detection.load(args.init, score_thresh=0.3)
    model = m.model.to(device)
    exp = comet_ml.Experiment(project_name="boem-arctic", workspace="bw4sz", log_code=False)
    exp.add_tags([args.tag, "arctic", "detector-finetune"])
    exp.log_parameters(vars(args) | {"gate": GATE, "iou": IOU, "n_arctic_train": len(arctic_train),
                                     "n_arctic_val": len(arctic_val)})
    history = {"before": evaluate(model, sets, device, exp, 0)}
    if args.epochs == 0:  # score-only: a checkpoint on another arm's val set
        return

    if args.freeze_backbone:
        model.backbone.model.requires_grad_(False)
    params = [q for q in model.parameters() if q.requires_grad]
    print(f"trainable parameters: {sum(q.numel() for q in params):,}", flush=True)
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    arctic_epoch = arctic_train + [t for t in arctic_train if len(t[1])] * (args.pos_repeat - 1)
    n_gulf = len(gulf_train) if args.gulf_per_epoch < 0 else args.gulf_per_epoch
    n_arctic = round(args.arctic_share / (1 - args.arctic_share) * n_gulf) if args.arctic_share else len(arctic_epoch)
    print(f"per epoch: {n_arctic:,} Arctic tile views ({len(arctic_train):,} tiles), {n_gulf:,} Gulf tiles", flush=True)
    steps = args.epochs * math.ceil((n_arctic + n_gulf) / args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        arctic = random.choices(arctic_epoch, k=n_arctic) if args.arctic_share else arctic_epoch
        pool = arctic + random.sample(gulf_train, n_gulf)
        random.shuffle(pool)
        for i in range(0, len(pool), args.batch):
            images, targets = [], []
            for path, boxes, _ in pool[i : i + args.batch]:
                image, b = flip(load_image(path), boxes.clone())
                images.append(image.to(device))
                targets.append({"boxes": b.to(device), "labels": torch.zeros(len(b), dtype=torch.int64, device=device)})
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = model(images, targets)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                exp.log_metrics({f"train_{k}": v.item() for k, v in losses.items()} | {"lr": sched.get_last_lr()[0]}, step=step)
        history[f"epoch{epoch}"] = evaluate(model, sets, device, exp, epoch)
        save(m, args, exp, history)  # every epoch, so a long run killed mid-way keeps its last finished epoch


def save(m, args, exp, history: dict) -> None:
    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    saved["state_dict"] = m.state_dict()
    saved["finetune"] = {"tag": args.tag, "data": str(args.data), "comet": exp.get_key()} | vars(args) | {"data": str(args.data)}
    out = args.data / "checkpoints" / f"{args.tag}_{exp.get_key()[:8]}.ckpt"
    out.parent.mkdir(exist_ok=True)
    torch.save(saved, out)
    (out.with_suffix(".json")).write_text(json.dumps(history, indent=1))
    exp.log_other("checkpoint", str(out))
    print("saved", out, "after", list(history)[-1], flush=True)


if __name__ == "__main__":
    main()
