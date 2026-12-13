"""Arctic fast loop: pick Training / Review frames each round while the LS 226 test set is still being labelled.

The Gulf selection heuristics do not discriminate here: on the zero-shot caches, 96% of frames with a box >= 0.65
are "uncertain" under human_review and 91% show crop/H-CAST disagreement, because both classifiers only know Gulf
species (belugas come out as Morus bassanus). The working filter is the detector itself: arm D (LLM-labelled ice)
cut ice false positives per tile from 0.167 to 0.013. So each round re-scores a candidate sample with the newest
detector and selects on its detection scores only, until an Arctic classifier exists.

    candidates  draw <= 400 frames per held-in flight (300 with a zero-shot box >= 0.30, 100 uniform) -> CSV for
                scripts/arctic_detect.py --frames
    select      read the detect CSV(s), pick Training and Review frames by stratum, write the round's selection CSV
    upload      upload the selection to "NOAA Bowhead 2025 - Training" / "- Review" with the detector's boxes
                pre-filled (no species: the Gulf classifier's names would anchor annotators)

    PYTHONPATH=. uv run python scripts/arctic_fastloop.py candidates --round 0
    PYTHONPATH=. uv run python scripts/arctic_fastloop.py select --round 0 --detections DIR
    PYTHONPATH=. uv run python scripts/arctic_fastloop.py upload --round 0 --model-id afecd4ee
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
REPO = Path(__file__).resolve().parents[1]
FAST = ARCTIC / "experiments" / "fastloop"
SEED = 20261213
FLOOR, GATE = 0.30, 0.65
N_DETECTED_CANDIDATES, N_UNIFORM_CANDIDATES = 300, 100
# Per camera group per round. Training: exhaustive labels for the detector. Review: confirm/correct pre-filled boxes.
TRAIN = {"detected": 50, "band": 30, "uniform": 20}
REVIEW = 67
REVIEW_PER_FLIGHT = 15


def camera(flight: str) -> str:
    if "_KAMERA_" not in flight:
        return "Nikon"
    return "KAMERA C" if flight.endswith("_C") else "KAMERA L+R"


def round_dir(k: int) -> Path:
    return FAST / f"round_{k}"


def already_used() -> set[str]:
    """Frame basenames in the test set, the arm-D LLM rounds, or any earlier fast-loop round."""
    used = set(pd.read_csv(ARCTIC / "annotations" / "test_sample.csv").image_path.map(os.path.basename))
    used |= {Path(p).name for f in (ARCTIC / "experiments" / "llm_arm").glob("round_*/labels.csv")
             for p in pd.read_csv(f).image_path}
    used |= {Path(p).name for f in FAST.glob("round_*/selection.csv") for p in pd.read_csv(f).image_path}
    return used


def candidates(k: int) -> None:
    summary = pd.read_csv(ARCTIC / "zeroshot_summary.csv")
    used = already_used()
    picks = []
    for flight in summary[~summary.test].flight:
        flight_dir = ARCTIC / "imagery" / flight
        cache = pd.read_csv(flight_dir / ".prediction_cache" / "pool_predictions.csv")
        max_score = cache.groupby("image_path")["score"].max()
        frames = pd.DataFrame({"image_path": [str(p) for p in sorted(flight_dir.iterdir()) if p.is_symlink()]})
        frames["zs_max"] = frames.image_path.map(lambda p: max_score.get(Path(p).name, 0.0))
        frames = frames[~frames.image_path.map(os.path.basename).isin(used)]
        detected = frames[frames.zs_max >= FLOOR]
        detected = detected.sample(min(N_DETECTED_CANDIDATES, len(detected)), random_state=SEED)
        rest = frames.drop(detected.index)
        uniform = rest.sample(min(N_UNIFORM_CANDIDATES, len(rest)), random_state=SEED)
        picks += [detected.assign(candidate="detected"), uniform.assign(candidate="uniform")]
    out = round_dir(k) / "candidates.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.concat(picks, ignore_index=True).assign(flight=lambda d: d.image_path.map(lambda p: Path(p).parent.name))
    df["camera"] = df.flight.map(camera)
    df.to_csv(out, index=False)
    print(f"{out}: {len(df)} frames\n{df.groupby(['camera', 'candidate']).size().to_string()}")


def select(k: int, detections: Path) -> None:
    cand = pd.read_csv(round_dir(k) / "candidates.csv")
    boxes = pd.concat(pd.read_csv(f) for f in sorted(detections.glob("*.csv")))
    missing = set(cand.image_path) - set(boxes.frame)
    if missing:
        raise SystemExit(f"{len(missing)} candidate frames have no detection row yet; is the detect job finished?")
    cand["max_score"] = cand.image_path.map(boxes.groupby("frame")["score"].max()).fillna(0.0)

    picks = []
    for cam, group in cand.groupby("camera"):
        # Stratum is the frame's max score under the round's detector, not the zero-shot one.
        strata = {
            "detected": group[group.max_score >= GATE],
            "band": group[(group.max_score >= FLOOR) & (group.max_score < GATE)],
            "uniform": group[group.candidate == "uniform"],
        }
        taken = set()
        for stratum, n in TRAIN.items():
            pool = strata[stratum][~strata[stratum].image_path.isin(taken)]
            chosen = pool.sample(min(n, len(pool)), random_state=SEED)
            taken |= set(chosen.image_path)
            picks.append(chosen.assign(instance="train", stratum=stratum))
        # Review, the pipeline's ordering: highest detection score first, capped per flight so one flight cannot fill it.
        pool = strata["detected"][~strata["detected"].image_path.isin(taken)].sort_values("max_score", ascending=False)
        review = pool.groupby("flight").head(REVIEW_PER_FLIGHT).head(REVIEW)
        picks.append(review.assign(instance="review", stratum="detected_top"))
    sel = pd.concat(picks, ignore_index=True).assign(round=k)
    sel.to_csv(round_dir(k) / "selection.csv", index=False)
    print(sel.groupby(["instance", "camera", "stratum"]).size().to_string())
    print(sel.groupby("instance").size().to_string())


def upload(k: int, detections: Path, model_id: str) -> None:
    from src import label_studio as ls_mod
    from src.annotators import _sftp_client_kwargs

    sel = pd.read_csv(round_dir(k) / "selection.csv")
    boxes = pd.concat(pd.read_csv(f) for f in sorted(detections.glob("*.csv"))).dropna(subset=["xmin"])
    boxes = boxes[boxes.score >= FLOOR].assign(label="Object", cropmodel_label="Object", comet_id=model_id)

    os.environ["LABEL_STUDIO_API_KEY"] = ls_mod.get_api_key()
    with initialize_config_dir(config_dir=str(REPO / "boem_conf"), version_base=None):
        cfg = compose(config_name="arctic_config")
    ls_cfg = cfg.annotation.label_studio
    sftp = ls_mod.create_sftp_client(**_sftp_client_kwargs(cfg.server))
    for (instance, flight), group in sel.groupby(["instance", "flight"]):
        frame_boxes = boxes[boxes.frame.isin(group.image_path)]
        pre = {name: g.drop(columns="frame") for name, g in frame_boxes.groupby("image_path")}
        ls_mod.upload_to_label_studio(
            images=group.image_path.tolist(), sftp_client=sftp, url=ls_cfg.url,
            project_name=ls_cfg.instances[instance].project_name, images_to_annotate_dir=str(ARCTIC / "imagery" / flight),
            folder_name=ls_cfg.folder_name, preannotations=pre or None, taxonomy_url=ls_cfg.taxonomy_url,
        )
        print(f"{instance} {flight}: {len(group)} frames, {len(frame_boxes)} boxes")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["candidates", "select", "upload"])
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--detections", type=Path, help="dir of scripts/arctic_detect.py CSVs for this round")
    parser.add_argument("--model-id", help="detector id stamped on pre-filled boxes")
    args = parser.parse_args()
    detections = args.detections or round_dir(args.round) / "detections"
    if args.step == "candidates":
        candidates(args.round)
    elif args.step == "select":
        select(args.round, detections)
    else:
        upload(args.round, detections, args.model_id)


if __name__ == "__main__":
    main()
