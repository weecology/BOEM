"""Log a detector's pooled box metrics at the production score gate to its Comet experiment.

The BOEM webapp landing page reads these from the Comet run tagged "production". DeepForest's
own box_recall/box_precision are means of per-tile ratios at the model's score_thresh (0.4),
not pooled metrics at the gate (weecology/DeepForest#1479), so they overstate production recall.

Pooled recall = matched GT boxes / all GT boxes, greedy by score, at IoU 0.3 (human boxes are
loose; the 1.1.0 gate was chosen at 0.3), keeping boxes with score >= predict.min_score from
boem_conf/boem_config.yaml. Two held-out sets:
  validation  test_max_empty_0_25.csv tiles, from scripts/eval_detection_checkpoint.py's predictions CSV
  zero_shot   the pinned holdout flights, from scripts/threshold_sweep.py's *_labelled_boxes.csv

    uv run python scripts/log_production_metrics.py <comet key> <validation_predictions.csv> <labelled_boxes.csv>

Run it at every detector promotion, next to scripts/tag_production.py.
"""
import glob
import os
import sys

import comet_ml
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

B = "/blue/ewhite/b.weinstein/BOEM"
VAL_CSV = f"{B}/training/crops/test_max_empty_0_25.csv"
HOLDOUT = ["JPG_20260202_141900", "JPG_20260201_134000"]
IOU = 0.3
COLS = ["xmin", "ymin", "xmax", "ymax"]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    inter = ix * iy
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def true_positives(preds: pd.DataFrame, gt: pd.DataFrame, thr: float) -> int:
    """Greedy one-to-one matching per image, highest score first."""
    gt_by_image = {k: g[COLS].to_numpy(float) for k, g in gt.groupby("image_path")}
    tp = 0
    for img, p in preds.groupby("image_path"):
        if img not in gt_by_image:
            continue
        m = iou(p.sort_values("score", ascending=False)[COLS].to_numpy(float), gt_by_image[img])
        used = np.zeros(m.shape[1], bool)
        for row in m:
            c = np.where((row >= thr) & ~used)[0]
            if len(c):
                used[c[np.argmax(row[c])]] = True
                tp += 1
    return tp


def pooled(preds: pd.DataFrame, gt: pd.DataFrame, frames: set, gate: float) -> dict:
    """Recall, precision and empty-frame accuracy at the gate, over `frames`."""
    p = preds[preds.image_path.isin(frames) & (preds.score >= gate)]
    tp = true_positives(p, gt, IOU)
    empty = frames - set(gt.image_path)
    return {"box_recall": tp / len(gt), "box_precision": tp / len(p),
            "empty_frame_accuracy": 1 - p[p.image_path.isin(empty)].image_path.nunique() / len(empty),
            "n_gt_boxes": len(gt), "n_frames": len(frames), "n_empty_frames": len(empty)}


def validation_set() -> tuple[pd.DataFrame, set]:
    g = pd.read_csv(VAL_CSV, low_memory=False)
    g["image_path"] = g.image_path.map(os.path.basename)
    return g[(g.empty_image != True) & (g.xmax > g.xmin) & (g.ymax > g.ymin)], set(g.image_path)


def zero_shot_set() -> tuple[pd.DataFrame, set]:
    raw = pd.concat([d[d.flight_name == f] for f in HOLDOUT
                     for d in map(pd.read_csv, glob.glob(f"{B}/annotations/*/{f}/*.csv"))])
    raw["image_path"] = raw.image_path.map(os.path.basename)
    # Human FalsePositive boxes mark hard negatives: frames holding only those count as empty.
    gt = raw[(raw.xmax > raw.xmin) & (raw.ymax > raw.ymin) & (raw.label != "FalsePositive")]
    return gt, set(raw.image_path)


def main(key: str, val_preds: str, zero_shot_preds: str) -> None:
    gate = float(OmegaConf.load("boem_conf/boem_config.yaml").predict.min_score)
    metrics = {"production_score_gate": gate, "production_iou_threshold": IOU}
    for name, path, (gt, frames) in [("validation", val_preds, validation_set()),
                                     ("zero_shot", zero_shot_preds, zero_shot_set())]:
        preds = pd.read_csv(path)
        preds["image_path"] = preds.image_path.map(os.path.basename)
        metrics |= {f"{name}_gate_{k}": v for k, v in pooled(preds, gt, frames, gate).items()}
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v:,}")
    exp = comet_ml.ExistingExperiment(previous_experiment=key, log_env_details=False, log_code=False,
                                      log_git_metadata=False, log_env_gpu=False, log_env_cpu=False)
    exp.log_metrics(metrics)
    exp.end()
    print(f"logged {len(metrics)} metrics to {key}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
