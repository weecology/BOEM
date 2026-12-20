"""Human arms A/B/C (one round): turn an LS 227 snapshot into per-arm labels.csv in the arm-D layout.

Human labels are exhaustive, so there is no Uncertain verdict. Every "Object" box an annotator kept or drew is an
Animal. Every zero-shot proposal >= 0.30 (the arm's detector for this round, here the e2bc547c cache) that overlaps no
human box (IoU < 0.1) is a FalsePositive, whether the annotator relabelled it FalsePositive or deleted it: both mean
"not an animal", and treating them alike keeps hard negatives comparable across annotators. Only frames with a
completed annotation are used. scripts/arctic_llm_arm_tiles.py then cuts tiles from each arm's labels.csv.

    python scripts/arctic_arms_labels.py SNAPSHOT_JSON ROUND
Writes arctic/experiments/arms/round_<k>/<arm>/labels.csv, plus timing.csv (lead_time per task, for annotator hours).
"""
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torchvision.ops import box_iou

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
FLOOR, MATCH = 0.30, 0.1


def human_boxes(tasks: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Object boxes in pixels per frame, and one timing row per completed task."""
    boxes, timing = [], []
    for t in tasks:
        anns = [a for a in t["annotations"] if not a.get("was_cancelled")]
        if not anns:
            continue
        name = t["data"]["image"].split("/")[-1]
        a = anns[-1]
        timing.append(dict(task_id=t["id"], image_path=name, lead_time=a.get("lead_time"), annotated_at=a.get("created_at")))
        for r in a["result"]:
            if r.get("type") != "rectanglelabels" or r["value"]["rectanglelabels"][0] != "Object":
                continue
            v, W, H = r["value"], r["original_width"], r["original_height"]
            boxes.append(dict(image_path=name, xmin=v["x"] * W / 100, ymin=v["y"] * H / 100,
                              xmax=(v["x"] + v["width"]) * W / 100, ymax=(v["y"] + v["height"]) * H / 100))
    return pd.DataFrame(boxes, columns=["image_path", "xmin", "ymin", "xmax", "ymax"]), pd.DataFrame(timing)


def main() -> None:
    snapshot, rnd = Path(sys.argv[1]), int(sys.argv[2])
    out = ARCTIC / "experiments" / "arms" / f"round_{rnd}"
    sel = pd.read_csv(out / "selection.csv").assign(image_path=lambda d: d.image_path.map(lambda p: Path(p).name))
    human, timing = human_boxes(json.loads(snapshot.read_text()))
    sel = sel[sel.image_path.isin(timing.image_path)]
    timing.merge(sel[["image_path", "arm"]]).to_csv(out / "timing.csv", index=False)
    for arm, frames in sel.groupby("arm"):
        rows = []
        for flight, g in frames.groupby("flight"):
            cache = pd.read_csv(ARCTIC / "imagery" / flight / ".prediction_cache" / "pool_predictions.csv")
            cache = cache[cache.image_path.isin(g.image_path) & (cache.score >= FLOOR)]
            for name in g.image_path:
                h, p = human[human.image_path == name], cache[cache.image_path == name]
                xy = ["xmin", "ymin", "xmax", "ymax"]
                if len(h) and len(p):
                    iou = box_iou(torch.tensor(p[xy].to_numpy(float)), torch.tensor(h[xy].to_numpy(float)))
                    p = p[(iou.max(1).values < MATCH).numpy()]
                rows += [dict(flight=flight, image_path=name, **b, score=None, verdict="Animal", species="") for b in h[xy].to_dict("records")]
                rows += [dict(flight=flight, image_path=name, **b, score=s, verdict="FalsePositive", species="")
                         for b, s in zip(p[xy].to_dict("records"), p.score)]
                if not len(h) and not len(p):  # nothing proposed or drawn: one plain-water tile via a zero-area row
                    rows.append(dict(flight=flight, image_path=name, xmin=0, ymin=0, xmax=0, ymax=0, score=None, verdict="Empty", species=""))
        df = pd.DataFrame(rows)
        (out / arm).mkdir(exist_ok=True)
        df.to_csv(out / arm / "labels.csv", index=False)
        print(f"{arm}: {frames.image_path.nunique()} frames, {(df.verdict == 'Animal').sum()} animals, "
              f"{(df.verdict == 'FalsePositive').sum()} false positives (proposals >= {FLOOR})")


if __name__ == "__main__":
    main()
