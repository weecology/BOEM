"""Why does Arctic fine-tuning raise Gulf val recall? Score several checkpoints on the fixed 2,000-tile Gulf val sample
(the one arctic_finetune_detector.py uses) at many gates, so a real gain (recall up at every gate, AP up) can be told
from a calibration shift (scores pushed over 0.65, same curve). Pooled TP/GT, greedy one-to-one matching at IoU 0.3.

    PYTHONPATH=. uv run python scripts/arctic_gulf_gate_sweep.py OUT.csv NAME=CKPT [NAME=CKPT ...]
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

from scripts.arctic_finetune_detector import GULF, IOU, load_image, read_tiles
from src import detection

GATES = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9]


@torch.no_grad()
def matched_scores(model, tiles, device) -> tuple[np.ndarray, np.ndarray, int]:
    """Score of every predicted box and whether it matches a GT box (greedy by score), plus total GT."""
    scores, hits, gt = [], [], 0
    model.eval()
    for i in range(0, len(tiles), 8):
        chunk = tiles[i : i + 8]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds = model([load_image(p).to(device) for p, _, _ in chunk])
        for (_, truth, _), pred in zip(chunk, preds):
            s, b = pred["scores"].float().cpu(), pred["boxes"].float().cpu()
            order = s.argsort(descending=True)
            s, b = s[order], b[order]
            gt += len(truth)
            used = torch.zeros(len(truth), dtype=torch.bool)
            iou = box_iou(b, truth) if len(truth) and len(b) else torch.zeros(len(b), len(truth))
            for k in range(len(b)):
                ok = False
                if len(truth):
                    cand = iou[k].masked_fill(used, -1)
                    j = int(cand.argmax())
                    if cand[j] >= IOU:
                        used[j], ok = True, True
                scores.append(float(s[k]))
                hits.append(ok)
    return np.array(scores), np.array(hits), gt


def main(out: Path, ckpts: list[str]) -> None:
    device = torch.device("cuda")
    val = random.Random(0).sample(read_tiles(GULF / "test_max_empty_0_25.csv", GULF), 2000)
    rows = []
    for name, path in (c.split("=", 1) for c in ckpts):
        m = detection.load(path, score_thresh=0.05)
        s, h, gt = matched_scores(m.model.to(device), val, device)
        order = np.argsort(-s)
        tp, fp = np.cumsum(h[order]), np.cumsum(~h[order])
        rec, prec = tp / gt, tp / (tp + fp)
        ap = float(np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(prec[::-1])[::-1]))
        for g in GATES:
            k = s >= g
            rows.append(dict(model=name, gate=g, recall=h[k].sum() / gt, precision=h[k].mean() if k.any() else 0,
                             tp=int(h[k].sum()), fp=int((~h[k]).sum()), gt=gt, ap=ap,
                             tp_score_median=float(np.median(s[h])), recall_max=h.sum() / gt))
        print(pd.DataFrame(rows[-len(GATES):]).round(4).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
