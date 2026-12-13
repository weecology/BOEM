"""Draw the fixed Arctic test set (Phase 2) from the held-out flights and optionally upload it to Label Studio.

Held-out flights are whole flights (adjacent frames overlap), never used for training or AL selection:
KAMERA fl102 (all three views, 2025-08-01) and Nikon surveys 207 (08-12) and 210 (08-21).
Per camera group (KAMERA center / KAMERA oblique / Nikon): N uniform-random frames, which measure false
positives and empty-frame accuracy, plus N frames with a zero-shot detection >= 0.30 (not already drawn),
which carry the positives. Every frame is labelled exhaustively, so recall is real.

Tasks are uploaded WITHOUT pre-annotations: zero-shot boxes are mostly sea ice with Gulf species names,
and pre-filling them would anchor annotators on the model that the test set is meant to score.

    uv run python scripts/arctic_test_sample.py            # draw and write the sample (needs finished caches)
    PYTHONPATH=. uv run python scripts/arctic_test_sample.py --upload   # then upload to "NOAA Bowhead 2025 - Test"
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir

ARCTIC = Path("/blue/ewhite/b.weinstein/BOEM/arctic")
REPO = Path(__file__).resolve().parents[1]
TEST_FLIGHTS = {
    "20250801_KAMERA_fl102_C": "KAMERA_center",
    "20250801_KAMERA_fl102_L": "KAMERA_oblique",
    "20250801_KAMERA_fl102_R": "KAMERA_oblique",
    "20250812_NIKON_207_103NCZ_8": "NIKON",
    "20250812_NIKON_207_104NCZ_8": "NIKON",
    "20250821_NIKON_210_106NCZ_8": "NIKON",
    "20250821_NIKON_210_107NCZ_8": "NIKON",
    "20250821_NIKON_210_108NCZ_8": "NIKON",
}
N_PER_STRATUM = 250
MIN_SCORE = 0.30
SEED = 20261212
OUT = ARCTIC / "annotations" / "test_sample.csv"


def frames() -> pd.DataFrame:
    """All held-out frames with their max zero-shot detection score (0 when none cached)."""
    rows = []
    for flight, camera in TEST_FLIGHTS.items():
        flight_dir = ARCTIC / "imagery" / flight
        cache = pd.read_csv(flight_dir / ".prediction_cache" / "pool_predictions.csv")  # fails if the job is unfinished
        max_score = cache.groupby("image_path")["score"].max()
        rows += [{"image_path": str(p), "flight": flight, "camera": camera,
                  "max_score": max_score.get(p.name, 0.0)} for p in sorted(flight_dir.glob("*")) if p.is_symlink()]
    return pd.DataFrame(rows)


def draw(df: pd.DataFrame) -> pd.DataFrame:
    picks = []
    for camera, group in df.groupby("camera"):
        uniform = group.sample(N_PER_STRATUM, random_state=SEED).assign(stratum="uniform")
        detected = group[(group.max_score >= MIN_SCORE) & ~group.image_path.isin(uniform.image_path)]
        detected = detected.sample(min(N_PER_STRATUM, len(detected)), random_state=SEED).assign(stratum="detected")
        picks += [uniform, detected]
    return pd.concat(picks, ignore_index=True)


def upload(sample: pd.DataFrame) -> None:
    from src import label_studio as ls_mod
    from src.annotators import _sftp_client_kwargs

    os.environ["LABEL_STUDIO_API_KEY"] = ls_mod.get_api_key()

    with initialize_config_dir(config_dir=str(REPO / "boem_conf"), version_base=None):
        cfg = compose(config_name="arctic_config")
    ls_cfg = cfg.annotation.label_studio
    sftp = ls_mod.create_sftp_client(**_sftp_client_kwargs(cfg.server))
    for flight, group in sample.groupby("flight"):
        ls_mod.upload_to_label_studio(
            images=group.image_path.tolist(), sftp_client=sftp, url=ls_cfg.url,
            project_name=ls_cfg.instances.test.project_name, images_to_annotate_dir=str(ARCTIC / "imagery" / flight),
            folder_name=ls_cfg.folder_name, preannotations=None, taxonomy_url=ls_cfg.taxonomy_url,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    if OUT.exists():
        sample = pd.read_csv(OUT)  # the test set is fixed once drawn
    else:
        sample = draw(frames())
        OUT.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(OUT, index=False)
        (ARCTIC / "test_flights.txt").write_text("\n".join(TEST_FLIGHTS) + "\n")
    print(sample.groupby(["camera", "stratum"]).size().to_string())
    if args.upload:
        upload(sample)


if __name__ == "__main__":
    main()
