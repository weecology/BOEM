"""Select one round of frames for the human Arctic arms and upload them to "Arctic - Train" (LS 227; "NOAA Bowhead 2025 - Training" before 2026-12-24).

Arms (Ben, 2026-12-13), 50 frames each per round, disjoint, from held-in flights only (test flights excluded):
    A_top_confidence   the 50 frames with the highest max detection score (ties: higher mean box score)
    C_random_detected  random among frames with a box >= 0.30
    B_random           random among all frames
Scores come from the arm's current detector. Round 0: every arm starts from the production detector e2bc547c, whose
boxes are the zero-shot caches (<flight>/.prediction_cache/pool_predictions.csv), so round 0 needs no GPU.
Round k > 0: A and C rank frames with their own round k-1 detector, run over every held-in flight by
scripts/arctic_detect.py --flight into arms/round_k/heldin_det/<arm>/<flight>.csv (Ben 2026-12-23: all held-in frames,
not a subsample). B is random, so its detector runs only on its 50 frames, for the pre-fill:
arms/round_k/heldin_det/B_random/B_random.csv (arctic_detect.py --frames arms/round_k/B_random_frames.csv --name B_random).
Every round excludes the test sample and all earlier rounds' frames. Each arm is pre-filled from its own detector.
Arm D (LLM labels) is separate: scripts/arctic_llm_arm_*.py.

All arms share one LS project; the arm of each frame is recorded in arctic_experiments/round_<k>_selection.csv
(committed) and arctic/experiments/arms/round_<k>/selection.csv. Arms are disjoint, so a frame's basename names its arm.
Boxes >= 0.65 (the pipeline's pre-fill gate) are pre-filled as "Object" for every arm; Gulf species names are hidden.

    PYTHONPATH=. uv run python scripts/arctic_arms.py --round 0            # select and write, no upload
    PYTHONPATH=. uv run python scripts/arctic_arms.py --round 0 --upload
    PYTHONPATH=. uv run python scripts/arctic_arms.py --round 1            # needs heldin_det/{A,C}; writes B_random_frames.csv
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


HELDIN = pd.read_csv(ARCTIC / "zeroshot_summary.csv").query("~test").flight.tolist()


def round_dir(rnd: int) -> Path:
    return ARCTIC / "experiments" / "arms" / f"round_{rnd}"


def frame_list() -> pd.DataFrame:
    """Every held-in frame: full path and flight."""
    return pd.DataFrame([{"image_path": str(p), "flight": f} for f in HELDIN
                         for p in sorted((ARCTIC / "imagery" / f).iterdir()) if p.is_symlink()])


def zero_shot_boxes() -> pd.DataFrame:
    return pd.concat([pd.read_csv(ARCTIC / "imagery" / f / ".prediction_cache" / "pool_predictions.csv").assign(flight=f)
                      for f in HELDIN], ignore_index=True)


def arm_boxes(rnd: int, arm: str) -> pd.DataFrame:
    """Boxes from an arm's own detector (scripts/arctic_detect.py output; rows with no score are box-free frames)."""
    files = sorted((round_dir(rnd) / "heldin_det" / arm).glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).dropna(subset=["score"])
    return df.assign(flight=df.frame.map(lambda f: Path(f).parent.name))


def with_stats(frames: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Per-frame max/mean box score (0 when no box)."""
    stats = boxes.groupby("image_path").score.agg(max_score="max", mean_score="mean")
    return frames.join(stats, on=frames.image_path.map(os.path.basename)).fillna({"max_score": 0.0, "mean_score": 0.0})


def select(a_df: pd.DataFrame, c_df: pd.DataFrame, b_df: pd.DataFrame, used: set[str]) -> pd.DataFrame:
    """A, then C, then B, each from what the earlier arms and rounds left. Round 0 passes the same frame table three times."""
    def free(df):
        return df[~df.image_path.map(os.path.basename).isin(used)]
    a = free(a_df).sort_values(["max_score", "mean_score"], ascending=False).head(N)
    used = used | set(a.image_path.map(os.path.basename))
    c = free(c_df).query("max_score >= @FLOOR").sample(N, random_state=SEED)
    used = used | set(c.image_path.map(os.path.basename))
    b = free(b_df).sample(N, random_state=SEED)
    return pd.concat([a.assign(arm="A_top_confidence"), c.assign(arm="C_random_detected"), b.assign(arm="B_random")],
                     ignore_index=True)


def upload(sel: pd.DataFrame, boxes: pd.DataFrame) -> None:
    """boxes: pre-fill candidates with flight and comet_id (the detector that made them)."""
    from src import label_studio as ls_mod
    from src.annotators import _sftp_client_kwargs

    boxes = boxes[boxes.score >= PREFILL].assign(label="Object", cropmodel_label="Object")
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
    k = args.round
    out = round_dir(k) / "selection.csv"
    if k == 0:
        boxes = zero_shot_boxes().assign(comet_id=ZERO_SHOT)
    else:  # each arm's own round k-1 detector; B's covers only its 50 frames, so it is read after selection
        n_frames = frame_list().groupby("flight").size()
        for arm in ("A_top_confidence", "C_random_detected"):
            det = round_dir(k) / "heldin_det" / arm
            missing = [f for f in HELDIN if not (det / f"{f}.csv").exists()
                       or pd.read_csv(det / f"{f}.csv", usecols=["frame"]).frame.nunique() < n_frames[f]]
            if missing and not out.exists():
                raise SystemExit(f"{arm}: held-in detection incomplete for {len(missing)} flights: {missing}")
        a_boxes, c_boxes = arm_boxes(k, "A_top_confidence"), arm_boxes(k, "C_random_detected")
    if out.exists():
        sel = pd.read_csv(out)  # a round is fixed once drawn
    else:
        used = set(pd.read_csv(ARCTIC / "annotations" / "test_sample.csv").image_path.map(os.path.basename))
        used |= {os.path.basename(p) for r in range(k) for p in pd.read_csv(round_dir(r) / "selection.csv").image_path}
        frames = frame_list()
        if k == 0:
            df = with_stats(frames, boxes)
            sel = select(df, df, df, used).assign(detector=ZERO_SHOT)
        else:
            sel = select(with_stats(frames, a_boxes), with_stats(frames, c_boxes), frames.assign(max_score=None, mean_score=None), used)
            sel["detector"] = sel.arm.map(lambda arm: f"round_{k - 1}/{arm}")
        sel = sel.assign(round=k)
        out.parent.mkdir(parents=True, exist_ok=True)
        sel.to_csv(out, index=False)
        (REPO / "arctic_experiments").mkdir(exist_ok=True)
        sel.to_csv(REPO / "arctic_experiments" / f"round_{k}_selection.csv", index=False)
    if k > 0:
        b_frames = round_dir(k) / "B_random_frames.csv"
        sel.query("arm == 'B_random'")[["image_path", "flight"]].to_csv(b_frames, index=False)
        b_det = round_dir(k) / "heldin_det" / "B_random" / "B_random.csv"
        if not b_det.exists():
            print(f"B pre-fill needs: sbatch slurm/arctic_detect.sh --ckpt <B ckpt> --out {b_det.parent} --frames {b_frames} --name B_random")
            if args.upload:
                raise SystemExit("B_random has no detections yet: run the command above, then --upload")
        b_boxes = arm_boxes(k, "B_random") if b_det.exists() else a_boxes.iloc[:0]
        boxes = pd.concat([b.assign(comet_id=f"round_{k - 1}/{arm}")[b.image_path.isin(sel[sel.arm == arm].image_path.map(os.path.basename))]
                           for arm, b in [("A_top_confidence", a_boxes), ("C_random_detected", c_boxes), ("B_random", b_boxes)]],
                          ignore_index=True)
    n_prefill = boxes[boxes.score >= PREFILL].groupby("image_path").size()
    sel["prefilled_boxes"] = sel.image_path.map(lambda p: n_prefill.get(os.path.basename(p), 0))
    print(sel.groupby("arm").agg(frames=("image_path", "size"), flights=("flight", "nunique"),
                                 median_max=("max_score", "median"), with_box030=("max_score", lambda s: (s >= FLOOR).sum()),
                                 prefilled=("prefilled_boxes", "sum")).to_string())
    if args.upload:
        upload(sel, boxes)


if __name__ == "__main__":
    main()
