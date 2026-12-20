"""Score detectors on the labelled part of LS 226 (human Arctic test set), per camera group.

    python scripts/arctic_score_test.py frames SNAPSHOT_JSON OUT_CSV          # full frame paths for arctic_detect.py --frames
    python scripts/arctic_score_test.py score SNAPSHOT_JSON OUT_CSV NAME=DETECTIONS_CSV ...

DETECTIONS_CSV comes from scripts/arctic_detect.py (floor 0.30). Pooled one-to-one matching, greedy by score, IoU 0.3,
at each gate in GATES. Per model x gate x camera group: frames, empty frames (no human box), GT boxes, TP, recall,
FP, FP per frame, and the share of frames / empty frames with any box >= gate ("flagged": the frames a screen at
that gate would keep, so 1 - flagged_empty is the share of empty frames it would let us delete).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
IOU, GATES = 0.3, (0.30, 0.50, 0.65)
XY = ["xmin", "ymin", "xmax", "ymax"]


def group(flight: str) -> str:
    if "NIKON" in flight:
        return "Nikon"
    return "KAMERA center" if flight.endswith("_C") else "KAMERA oblique"


def ground_truth(snapshot: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, boxes = [], []
    for t in json.loads(snapshot.read_text()):
        anns = [a for a in t["annotations"] if not a.get("was_cancelled")]
        if not anns:
            continue
        name, flight = t["data"]["image"].split("/")[-1], t["data"]["flight_name"]
        frames.append(dict(image_path=name, flight=flight, frame=str(ARCTIC / "imagery" / flight / name), group=group(flight)))
        for r in anns[-1]["result"]:
            if r.get("type") == "rectanglelabels" and r["value"]["rectanglelabels"][0] == "Object":
                v, W, H = r["value"], r["original_width"], r["original_height"]
                boxes.append(dict(image_path=name, xmin=v["x"] * W / 100, ymin=v["y"] * H / 100,
                                  xmax=(v["x"] + v["width"]) * W / 100, ymax=(v["y"] + v["height"]) * H / 100))
    return pd.DataFrame(frames), pd.DataFrame(boxes, columns=["image_path", *XY])


def match(pred: pd.DataFrame, gt: pd.DataFrame) -> int:
    """True positives in one frame: greedy one-to-one by score at IoU >= IOU."""
    if not len(pred) or not len(gt):
        return 0
    pred = pred.sort_values("score", ascending=False)
    iou = box_iou(torch.tensor(pred[XY].to_numpy(float)), torch.tensor(gt[XY].to_numpy(float))).numpy()
    used, tp = set(), 0
    for row in iou:
        free = [(v, j) for j, v in enumerate(row) if j not in used and v >= IOU]
        if free:
            used.add(max(free)[1])
            tp += 1
    return tp


def score(frames: pd.DataFrame, gt: pd.DataFrame, det: pd.DataFrame, gate: float) -> pd.DataFrame:
    det = det.dropna(subset=["xmin"])
    det = det[det.score >= gate]
    rows = []
    for f in frames.itertuples():
        p, g = det[det.image_path == f.image_path], gt[gt.image_path == f.image_path]
        tp = match(p, g)
        rows.append(dict(group=f.group, is_empty=len(g) == 0, gt=len(g), tp=tp, fp=len(p) - tp, flagged=len(p) > 0))
    per = pd.DataFrame(rows)
    out = []
    for name, d in [*per.groupby("group"), ("all", per)]:
        e = d[d.is_empty]
        out.append(dict(group=name, frames=len(d), empty_frames=len(e), gt=d["gt"].sum(), tp=d.tp.sum(),
                        recall=d.tp.sum() / d["gt"].sum() if d["gt"].sum() else np.nan, fp=d.fp.sum(),
                        fp_per_frame=d.fp.sum() / len(d), fp_per_empty_frame=e.fp.sum() / len(e) if len(e) else np.nan,
                        flagged_frames=d.flagged.mean(), flagged_empty=e.flagged.mean() if len(e) else np.nan))
    return pd.DataFrame(out)


def main() -> None:
    cmd, snapshot, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    frames, gt = ground_truth(snapshot)
    if cmd == "frames":
        frames.assign(image_path=frames.frame)[["image_path", "flight", "group"]].to_csv(out, index=False)  # arctic_detect.py reads full paths
        print(f"{len(frames)} frames, {gt.image_path.nunique()} with boxes, {len(gt)} boxes -> {out}")
        return
    res = []
    for arg in sys.argv[4:]:
        name, path = arg.split("=", 1)
        det = pd.read_csv(path)
        missing = set(frames.frame) - set(det.frame)
        assert not missing, f"{name}: {len(missing)} test frames not in {path}"
        res += [score(frames, gt, det, gate).assign(model=name, gate=gate) for gate in GATES]
    df = pd.concat(res, ignore_index=True)
    df = df[["model", "gate", *[c for c in df if c not in ("model", "gate")]]]
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.precision", 3):
        print(df[df.group == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
