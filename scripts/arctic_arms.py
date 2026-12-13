"""Select one round of frames for the human Arctic arms and upload them to "NOAA Bowhead 2025 - Training".

Arms (Ben, 2026-12-13), 50 frames each per round, disjoint, from held-in flights only (test flights excluded):
    A_top_confidence   the 50 frames with the highest max detection score (ties: higher mean box score)
    C_random_detected  random among frames with a box >= 0.30
    B_random           random among all frames
Scores come from the arm's current detector. Round 0: every arm starts from the production detector e2bc547c, whose
boxes are the zero-shot caches (<flight>/.prediction_cache/pool_predictions.csv), so round 0 needs no GPU.
Arm D (LLM labels) is separate: scripts/arctic_llm_arm_*.py.

All arms share one LS project; the arm of each frame is recorded in arctic_experiments/round_<k>_selection.csv
(committed) and arctic/experiments/arms/round_<k>/selection.csv. Arms are disjoint, so a frame's basename names its arm.
Boxes >= 0.65 (the pipeline's pre-fill gate) are pre-filled as "Object" for every arm; Gulf species names are hidden.

    PYTHONPATH=. uv run python scripts/arctic_arms.py --round 0            # select and write, no upload
    PYTHONPATH=. uv run python scripts/arctic_arms.py --round 0 --upload
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
REPO = Path(__file__).resolve().parents[1]
N, SEED, FLOOR, PREFILL = 50, 20261213, 0.30, 0.65
ZERO_SHOT = "e2bc547c"


def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-frame max/mean score on held-in flights (0 when no box), and the boxes themselves."""
    summary = pd.read_csv(ARCTIC / "zeroshot_summary.csv")
    rows, boxes = [], []
    for flight in summary[~summary.test].flight:
        flight_dir = ARCTIC / "imagery" / flight
        cache = pd.read_csv(flight_dir / ".prediction_cache" / "pool_predictions.csv")
        stats = cache.groupby("image_path").score.agg(["max", "mean"])
        rows += [{"image_path": str(p), "flight": flight,
                  "max_score": stats["max"].get(p.name, 0.0), "mean_score": stats["mean"].get(p.name, 0.0)}
                 for p in sorted(flight_dir.iterdir()) if p.is_symlink()]
        boxes.append(cache.assign(flight=flight))
    return pd.DataFrame(rows), pd.concat(boxes, ignore_index=True)


def select(df: pd.DataFrame, used: set[str]) -> pd.DataFrame:
    df = df[~df.image_path.map(os.path.basename).isin(used)]
    a = df.sort_values(["max_score", "mean_score"], ascending=False).head(N)
    rest = df.drop(a.index)
    c = rest[rest.max_score >= FLOOR].sample(N, random_state=SEED)
    b = rest.drop(c.index).sample(N, random_state=SEED)
    return pd.concat([a.assign(arm="A_top_confidence"), c.assign(arm="C_random_detected"), b.assign(arm="B_random")],
                     ignore_index=True)


def upload(sel: pd.DataFrame, boxes: pd.DataFrame) -> None:
    from src import label_studio as ls_mod
    from src.annotators import _sftp_client_kwargs

    boxes = boxes[boxes.score >= PREFILL].assign(label="Object", cropmodel_label="Object", comet_id=ZERO_SHOT)
    os.environ["LABEL_STUDIO_API_KEY"] = ls_mod.get_api_key()
    with initialize_config_dir(config_dir=str(REPO / "boem_conf"), version_base=None):
        cfg = compose(config_name="arctic_config")
    ls_cfg = cfg.annotation.label_studio
    sftp = ls_mod.create_sftp_client(**_sftp_client_kwargs(cfg.server))
    for flight, group in sel.groupby("flight"):
        names = set(group.image_path.map(os.path.basename))
        pre = {name: g.drop(columns="flight") for name, g in boxes[boxes.flight == flight].groupby("image_path")
               if name in names}
        ls_mod.upload_to_label_studio(
            images=group.image_path.tolist(), sftp_client=sftp, url=ls_cfg.url,
            project_name=ls_cfg.instances.train.project_name, images_to_annotate_dir=str(ARCTIC / "imagery" / flight),
            folder_name=ls_cfg.folder_name, preannotations=pre or None, taxonomy_url=ls_cfg.taxonomy_url,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    if args.round != 0:
        raise SystemExit("rounds > 0 score frames with each arm's own fine-tuned detector; not written yet")

    out = ARCTIC / "experiments" / "arms" / f"round_{args.round}" / "selection.csv"
    df, boxes = frames()
    if out.exists():
        sel = pd.read_csv(out)  # a round is fixed once drawn
    else:
        used = set(pd.read_csv(ARCTIC / "annotations" / "test_sample.csv").image_path.map(os.path.basename))
        sel = select(df, used).assign(round=args.round, detector=ZERO_SHOT)
        out.parent.mkdir(parents=True, exist_ok=True)
        sel.to_csv(out, index=False)
        (REPO / "arctic_experiments").mkdir(exist_ok=True)
        sel.to_csv(REPO / "arctic_experiments" / f"round_{args.round}_selection.csv", index=False)
    n_prefill = boxes[boxes.score >= PREFILL].groupby("image_path").size()
    sel["prefilled_boxes"] = sel.image_path.map(lambda p: n_prefill.get(os.path.basename(p), 0))
    print(sel.groupby("arm").agg(frames=("image_path", "size"), flights=("flight", "nunique"),
                                 median_max=("max_score", "median"), with_box030=("max_score", lambda s: (s >= FLOOR).sum()),
                                 prefilled=("prefilled_boxes", "sum")).to_string())
    if args.upload:
        upload(sel, boxes)


if __name__ == "__main__":
    main()
