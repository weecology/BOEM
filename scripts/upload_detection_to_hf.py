"""Upload the current BOEM detection model to the Hugging Face Hub as a PR.

Follows https://deepforest.readthedocs.io/en/stable/development/contributing.html#upload-to-hugging-face-hub
Auth: reads token from $HF_HOME/token (set via `huggingface-cli login`) or $HF_TOKEN.

Usage: python -m scripts.upload_detection_to_hf OUT_DIR [--push]
Without --push the files are only written to OUT_DIR for inspection.
"""
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from src import detection

CHECKPOINT = (
    "/blue/ewhite/b.weinstein/BOEM/training/checkpoints/small_objects/anchors_birdinit/"
    "e2bc547c610a4154b8dfd19cda35de5f/epoch14-val_cls0.0677.ckpt"
)
REPO_ID = "weecology/deepforest-marine-biodiversity"
MODEL_CARD = Path(__file__).with_name("hf_model_card.md")

out_dir = Path(sys.argv[1])
model = detection.load(CHECKPOINT, score_thresh=0.65)
model.model.save_pretrained(out_dir)

config_path = out_dir / "config.json"
config = json.loads(config_path.read_text())
# The input size is not in the weights, and save_pretrained does not record it.
config.update(label_dict={"Object": 0}, score_thresh=0.65, min_size=1000, max_size=1000)
config_path.write_text(json.dumps(config, indent=2) + "\n")
shutil.copy(MODEL_CARD, out_dir / "README.md")
# The DINOv3 license requires a copy to ship with the weights.
license_file = hf_hub_download("weecology/deepforest-tree-dinov3", "DINOV3_LICENSE.md")
shutil.copy(license_file, out_dir / "DINOV3_LICENSE.md")

if "--push" in sys.argv:
    commit = HfApi().upload_folder(
        repo_id=REPO_ID,
        folder_path=out_dir,
        create_pr=True,
        commit_message="DINOv3 RetinaNet detector with 16 px anchors (BOEM 1.1)",
    )
    print(commit.pr_url)
