"""Zero-shot holdout operating points: box recall, box precision, false boxes and empty-frame accuracy, per model.

Empty frames are the holdout frames whose only annotations are human-marked FalsePositive boxes (hard negatives).
python scripts/zero_shot_operating_points.py label=*_labelled_boxes.csv@thr1,thr2 ...
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from size_taxon_recall import B, HOLDOUT, match, zero_shot_gt

IOU = 0.3
raw = pd.concat([d[d.flight_name == f] for f in HOLDOUT for d in map(pd.read_csv, glob.glob(f"{B}/annotations/*/{f}/*.csv"))])
raw["image_path"] = raw.image_path.map(os.path.basename)
gt = zero_shot_gt().reset_index(drop=True)
empty = set(raw.image_path) - set(gt.image_path)
fpgt = raw[raw.label == "FalsePositive"].reset_index(drop=True)
rows = []
for arg in sys.argv[1:]:
    name, rest = arg.split("=", 1)
    path, thrs = rest.split("@")
    p = pd.read_csv(path)
    p = p[p.image_path.isin(raw.image_path)]
    for t in map(float, thrs.split(",")):
        q = p[p.score >= t]
        pr, matched = match(q, gt, IOU)
        _, on_fp = match(q, fpgt, IOU)
        tp, n = int(pr.tp.sum()), len(pr)
        fe = q[q.image_path.isin(empty)].image_path.value_counts()
        rows.append({"model": name, "score >=": t, "box recall %": round(100 * tp / len(gt), 1),
                     "box precision %": round(100 * tp / n, 1), "TP": tp, "false boxes": n - tp,
                     "false boxes on human-empty frames": int(fe.sum()),
                     f"empty-frame accuracy % (n={len(empty)})": round(100 * (1 - len(fe) / len(empty)), 1),
                     "human FalsePositive objects re-detected": f"{int(np.isfinite(on_fp).sum())}/{len(fpgt)}"})
print(f"GT objects {len(gt)}, frames {raw.image_path.nunique()}, human-empty frames {len(empty)}, IoU {IOU}")
print(pd.DataFrame(rows).set_index(["model", "score >="]).T.to_string())
