"""Load transformed_taxonomy.json and build hierarchical label mappings (family, genus, species).

The same file is the species dropdown in every Label Studio project (nested value / alias / children).
We extract (family, genus, species) for each species leaf and build
stable id mappings and species_name -> (family_id, genus_id, species_id).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _walk_species(node: dict[str, Any], family: str | None = None) -> list[tuple[str, str, str]]:
    """Recursively collect (family, genus, species) scientific names.

    The tree has no rank field, so ranks come from the names: families end in "idae" and species are
    binomial leaves. Ambiguous "A/B" leaves are annotation labels, not species.
    """
    name = node["alias"]
    if name.endswith("idae"):
        family = name
    if node["children"]:
        return [t for child in node["children"] for t in _walk_species(child, family)]
    if family is None or " " not in name or "/" in name:
        return []
    return [(family, name.split()[0], name)]


def load_taxonomy(taxonomy_path: str | Path) -> tuple[list[tuple[str, str, str]], dict[str, tuple[int, int, int]]]:
    """Load taxonomy JSON and build species list and name -> (family_id, genus_id, species_id).

    Returns:
        species_triples: list of (family_scientificName, genus_scientificName, species_scientificName).
        name_to_ids: dict mapping species_scientificName (and normalized "Genus species") to
            (family_id, genus_id, species_id). IDs are 0-based, stable order (sorted unique names).
    """
    path = Path(taxonomy_path)
    with path.open() as f:
        data = json.load(f)
    triples: list[tuple[str, str, str]] = []
    for root in data["items"]:
        triples.extend(_walk_species(root))
    families = sorted({t[0] for t in triples})
    genera = sorted({t[1] for t in triples})
    species_list = sorted({t[2] for t in triples})
    family_to_id = {f: i for i, f in enumerate(families)}
    genus_to_id = {g: i for i, g in enumerate(genera)}
    species_to_id = {s: i for i, s in enumerate(species_list)}
    name_to_ids: dict[str, tuple[int, int, int]] = {}
    for family, genus, species in triples:
        fid = family_to_id[family]
        gid = genus_to_id[genus]
        sid = species_to_id[species]
        name_to_ids[species] = (fid, gid, sid)
        # Also map "Genus species" (same as scientificName for binomials)
        name_to_ids[f"{genus} {species}"] = (fid, gid, sid)
    return triples, name_to_ids


def get_nb_classes(taxonomy_path: str | Path) -> list[int]:
    """Return [n_species, n_genera, n_families] for hierarchical model head sizes."""
    triples, _ = load_taxonomy(taxonomy_path)
    n_families = len({t[0] for t in triples})
    n_genera = len({t[1] for t in triples})
    n_species = len({t[2] for t in triples})
    return [n_species, n_genera, n_families]


def load_taxonomy_restricted_to_species(
    taxonomy_path: str | Path,
    species_names: set[str] | list[str],
    include_ancestor_labels: bool = False,
) -> tuple[list[int], dict[str, tuple[int, int, int]]]:
    """Build nb_classes and name_to_ids only for species that appear in the given set.

    Use this to match CropModel: classes = only those present in the training data
    (and in the taxonomy). species_names is the set of labels from your data
    (e.g. "Actitis macularius"). Only species in both the data and the taxonomy
    are included; their families and genera define the hierarchy sizes.

    If include_ancestor_labels is True, name_to_ids is also populated for Family
    and Genus scientificNames (e.g. "Delphinidae", "Tursiops"). Each ancestor
    maps to a representative (fid, gid, sid) from the first species in that
    family/genus in the restricted set (for use as training targets when the
    annotation is labeled only at family or genus level).

    Indeterminate "X sp" labels (e.g. "Larus sp", "Delphinidae sp") are always given
    their own ids, whatever include_ancestor_labels says. They carry the REAL ancestor
    ids for the ranks the annotator actually reached and a synthetic id for each finer
    rank, so a "Delphinidae sp" crop trains the family head alongside Tursiops truncatus
    without pretending to be any particular species. Prefer these over the representative
    mapping above: a representative target teaches the species head a species the
    annotator explicitly declined to call.

    Returns:
        nb_classes: [n_species, n_genera, n_families] for the restricted set.
        name_to_ids: dict from species (and optionally ancestor) name to (family_id, genus_id, species_id).
    """
    triples, _ = load_taxonomy(taxonomy_path)
    want = set(species_names)
    restricted = [(f, g, s) for (f, g, s) in triples if s in want]
    if not restricted:
        return [0, 0, 0], {}

    # "Larus sp" -> genus Larus; "Delphinidae sp" -> family Delphinidae. Anything whose stem
    # is neither a genus nor a family in the taxonomy is left for the caller (e.g. the
    # TURTLE_CLASS block in USGS_hierarchical.py, whose stem is absent from the taxonomy).
    all_genus_family = {g: f for (f, g, _) in triples}
    all_families = {f for (f, _, _) in triples}
    indeterminate_genus: dict[str, str] = {}
    indeterminate_family: dict[str, str] = {}
    for name in sorted(want):
        stem, _, suffix = str(name).rpartition(" ")
        if suffix != "sp" or not stem:
            continue
        if stem in all_genus_family:
            indeterminate_genus[name] = stem
        elif stem in all_families:
            indeterminate_family[name] = stem

    families = sorted(
        {t[0] for t in restricted}
        | {all_genus_family[g] for g in indeterminate_genus.values()}
        | set(indeterminate_family.values())
    )
    genera = sorted({t[1] for t in restricted} | set(indeterminate_genus.values()))
    species_list = sorted({t[2] for t in restricted})
    family_to_id = {f: i for i, f in enumerate(families)}
    genus_to_id = {g: i for i, g in enumerate(genera)}
    species_to_id = {s: i for i, s in enumerate(species_list)}

    # Synthetic ids for the ranks an indeterminate label does not determine, appended after
    # the real ids so existing species/genus ids keep their meaning.
    next_species_id = len(species_list)
    next_genus_id = len(genera)

    name_to_ids: dict[str, tuple[int, int, int]] = {}
    for family, genus, species in restricted:
        fid = family_to_id[family]
        gid = genus_to_id[genus]
        sid = species_to_id[species]
        name_to_ids[species] = (fid, gid, sid)
        name_to_ids[f"{genus} {species}"] = (fid, gid, sid)
        if include_ancestor_labels:
            # Map ancestor names to this (fid, gid, sid); first occurrence wins.
            if family not in name_to_ids:
                name_to_ids[family] = (fid, gid, sid)
            if genus not in name_to_ids:
                name_to_ids[genus] = (fid, gid, sid)

    for name, genus in indeterminate_genus.items():
        name_to_ids[name] = (family_to_id[all_genus_family[genus]], genus_to_id[genus], next_species_id)
        next_species_id += 1
    for name, family in indeterminate_family.items():
        name_to_ids[name] = (family_to_id[family], next_genus_id, next_species_id)
        next_genus_id += 1
        next_species_id += 1

    nb_classes = [next_species_id, next_genus_id, len(families)]
    return nb_classes, name_to_ids
