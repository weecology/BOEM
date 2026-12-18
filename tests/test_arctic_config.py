"""The Arctic config must never write into the Gulf survey's data, Comet project or Label Studio projects."""
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONF_DIR = Path(__file__).resolve().parents[1] / "boem_conf"
BOEM_DATA = "/blue/ewhite/b.weinstein/BOEM/"
ARCTIC_ROOT = "/blue/ewhite/b.weinstein/BOEM/arctic/"
# Read-only model inputs shared with the Gulf production pipeline.
SHARED_INPUTS = {"detection_model.checkpoint", "classification_model.checkpoint"}


def _leaves(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, f"{prefix}{k}.")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _leaves(v, f"{prefix}{i}.")
    else:
        yield prefix.rstrip("."), node


def test_arctic_paths_isolated():
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="arctic_config")
    leaves = dict(_leaves(OmegaConf.to_container(cfg, resolve=False)))

    leaked = {k: v for k, v in leaves.items()
              if isinstance(v, str) and v.startswith(BOEM_DATA) and not v.startswith(ARCTIC_ROOT)
              and k not in SHARED_INPUTS}
    assert not leaked, leaked

    assert cfg.comet.project == "boem-arctic"
    instances = cfg.annotation.label_studio.instances
    assert all(i.project_name.startswith("NOAA Bowhead 2025") for i in instances.values())
    assert cfg.annotation.label_studio.taxonomy_url.endswith("/arctic_taxonomy.json")
