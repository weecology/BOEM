"""Project configs (boem_conf/project/) must keep each project's writes inside its own root."""
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONF_DIR = Path(__file__).resolve().parents[1] / "boem_conf"
PROJECTS = sorted(p.stem for p in (CONF_DIR / "project").glob("*.yaml"))
BOEM_DATA = "/blue/ewhite/b.weinstein/BOEM/"
# Read-only inputs a project may share with the Gulf production pipeline.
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


def _compose(project: str):
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        return compose(config_name="boem_config", overrides=[f"project={project}"])


def test_gulf_is_the_default_and_overrides_nothing():
    """gulf.yaml sets only the project block, so a run without project= is unchanged by projects."""
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        assert compose(config_name="boem_config").project.name == "gulf"
    assert set(OmegaConf.load(CONF_DIR / "project" / "gulf.yaml")) == {"project"}


@pytest.mark.parametrize("project", PROJECTS)
def test_paths_stay_under_project_root(project):
    cfg = _compose(project)
    assert cfg.project.name == project
    assert cfg.project.source in {"disk", "globus"} and cfg.project.retention in {"keep", "delete_empties"}
    if cfg.project.source == "globus":
        assert cfg.project.globus.endpoint and cfg.project.globus.path
    root = cfg.project.root.rstrip("/") + "/"
    leaves = dict(_leaves(OmegaConf.to_container(cfg, resolve=True)))
    leaked = {k: v for k, v in leaves.items()
              if isinstance(v, str) and v.startswith(BOEM_DATA) and not (v.rstrip("/") + "/").startswith(root)
              and k not in SHARED_INPUTS}
    assert not leaked, leaked


@pytest.mark.parametrize("project", PROJECTS)
def test_label_studio_projects_are_train_test_review(project):
    """Every project has the pipeline's three instances, named "<label> - Train / Test / Review"."""
    cfg = _compose(project)
    names = {k: v.project_name for k, v in cfg.annotation.label_studio.instances.items()}
    label = cfg.project.label_studio
    assert names == {"train": f"{label} - Train", "validation": f"{label} - Test", "review": f"{label} - Review"}


def test_label_studio_projects_are_unique_across_projects():
    names = [i.project_name for p in PROJECTS for i in _compose(p).annotation.label_studio.instances.values()]
    assert len(names) == len(set(names))


def test_arctic_is_isolated_from_gulf_services():
    cfg = _compose("arctic")
    assert cfg.comet.project == "boem-arctic"
    assert cfg.annotation.label_studio.taxonomy_url.endswith("/arctic_taxonomy.json")
