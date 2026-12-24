"""Choose a batch of a project's frames and stage it as one local folder, then print that folder (the image_dir).

    uv run python scripts/stage_batch.py neaq 2022.02.06 --n 5000
    uv run python scripts/stage_batch.py gulf JPG_20241107_135800 --n 200 --batch test_200

A whole disk folder is used in place; a subset or a Globus batch lands in <project.root>/batches/<batch>.
Globus needs `module load globus` and a logged-in CLI.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

from hydra import compose, initialize_config_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import sources  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("project", help="boem_conf/project/<project>.yaml")
p.add_argument("folder", nargs="?", default="", help="folder under the source; empty = everything")
p.add_argument("--n", type=int, help="frames to choose at random; default all")
p.add_argument("--batch", default=f"{datetime.now():%Y%m%d_%H%M%S}", help="batch name (folder under batches/)")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "boem_conf"), version_base=None):
    project = compose(config_name="boem_config", overrides=[f"project={a.project}"]).project
frames = sources.choose(project, sources.list_frames(project, a.folder), n=a.n, seed=a.seed)
assert len(frames), f"no new frames under {a.folder!r} for project {a.project}"
print(f"{len(frames)} frames, {frames.bytes.sum() / 1e9:.2f} GB", flush=True)
image_dir = sources.stage(project, frames, a.batch)
# slurm/run_batch.sh's pipeline job reads image_dir from here: a whole disk folder is not under batches/.
record = Path(project.root) / "batches" / f"{a.batch}.txt"
record.parent.mkdir(parents=True, exist_ok=True)
record.write_text(str(image_dir))
print(image_dir)
