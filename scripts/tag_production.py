"""Move the Comet "production" tag to a promoted model.

The BOEM webapp shows metrics only from bw4sz/boem experiments tagged "production",
so run this as part of every detector or classifier promotion:

    uv run python scripts/tag_production.py detection e2bc547c610a4154b8dfd19cda35de5f
    uv run python scripts/tag_production.py classification 0139af8cad264f569519cd06074acd66

The tag is removed from any other experiment carrying the same task tag
("detection" or "classification"), so each task has exactly one production run.
"""
import sys

import comet_ml

task, key = sys.argv[1:3]
api = comet_ml.API()
for exp in api.get_experiments("bw4sz", "boem"):
    tags = exp.get_tags()
    if exp.id != key and "production" in tags and task in tags:
        exp.remove_tag("production")
        print(f"removed production from {exp.id} {exp.name}")
exp = api.get_experiment_by_key(key)
assert task in exp.get_tags(), f"{key} is not tagged {task!r}"
exp.add_tag("production")
print(f"tagged {exp.id} {exp.name}: {exp.get_tags()}")
