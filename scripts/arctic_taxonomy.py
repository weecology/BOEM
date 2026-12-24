"""Build arctic_taxonomy.json: the Gulf transformed_taxonomy.json plus Arctic (Beaufort/Chukchi) taxa.

Gulf nodes are kept unchanged, so Gulf model predictions still prefill and the rank rollup still works.
New taxa are inserted under their deepest existing ancestor. Labels are stored as the node alias
(scientific name), so only the alias must be exact.

    uv run python scripts/arctic_taxonomy.py
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Each entry: ancestor aliases from the root, then (alias, common name) pairs to create below them.
ADDITIONS = [
    # Cetaceans
    (["Mammalia", "Theria", "Eutheria", "Cetacea", "Mysticeti", "Balaenidae"],
     [("Balaena", "Bowhead Whales"), ("Balaena mysticetus", "Bowhead Whale")]),
    (["Mammalia", "Theria", "Eutheria", "Cetacea", "Mysticeti"],
     [("Eschrichtiidae", "Gray Whales"), ("Eschrichtius", "Gray Whales"), ("Eschrichtius robustus", "Gray Whale")]),
    (["Mammalia", "Theria", "Eutheria", "Cetacea", "Odontoceti"],
     [("Monodontidae", "Belugas, Narwhals"), ("Delphinapterus", "Belugas"), ("Delphinapterus leucas", "Beluga, White Whale")]),
    (["Mammalia", "Theria", "Eutheria", "Cetacea", "Odontoceti", "Monodontidae"],
     [("Monodon", "Narwhals"), ("Monodon monoceros", "Narwhal")]),
    # Pinnipeds
    (["Mammalia", "Theria", "Eutheria", "Carnivora", "Caniformia", "Phocidae"],
     [("Pusa", "Ringed Seals"), ("Pusa hispida", "Ringed Seal")]),
    (["Mammalia", "Theria", "Eutheria", "Carnivora", "Caniformia", "Phocidae"],
     [("Erignathus", "Bearded Seals"), ("Erignathus barbatus", "Bearded Seal")]),
    (["Mammalia", "Theria", "Eutheria", "Carnivora", "Caniformia", "Phocidae"],
     [("Histriophoca", "Ribbon Seals"), ("Histriophoca fasciata", "Ribbon Seal")]),
    (["Mammalia", "Theria", "Eutheria", "Carnivora", "Caniformia", "Phocidae", "Phoca"],
     [("Phoca largha", "Spotted Seal, Largha Seal")]),
    (["Mammalia", "Theria", "Eutheria", "Carnivora", "Caniformia"],
     [("Odobenidae", "Walruses"), ("Odobenus", "Walruses"), ("Odobenus rosmarus", "Walrus")]),
    # Terrestrial mammals seen on ice or tundra
    (["Mammalia", "Theria", "Eutheria", "Carnivora", "Caniformia"],
     [("Ursidae", "Bears"), ("Ursus", "Bears"), ("Ursus maritimus", "Polar Bear")]),
    (["Mammalia", "Theria", "Eutheria", "Carnivora", "Caniformia"],
     [("Canidae", "Dogs, Foxes"), ("Vulpes", "Foxes"), ("Vulpes lagopus", "Arctic Fox")]),
    (["Mammalia", "Theria", "Eutheria"],
     [("Artiodactyla", "Even-Toed Ungulates"), ("Cervidae", "Deer"), ("Rangifer", "Caribou"),
      ("Rangifer tarandus", "Caribou, Reindeer")]),
    # Waterfowl
    (["Aves", "Anseriformes", "Anatidae", "Anatinae", "Somateria"],
     [("Somateria fischeri", "Spectacled Eider")]),
    (["Aves", "Anseriformes", "Anatidae", "Anatinae"],
     [("Polysticta", "Steller's Eiders"), ("Polysticta stelleri", "Steller's Eider")]),
    (["Aves", "Anseriformes", "Anatidae", "Anserinae"],
     [("Anser", "Gray Geese"), ("Anser albifrons", "Greater White-Fronted Goose")]),
    # Gulls
    (["Aves", "Charadriiformes", "Laridae"],
     [("Pagophila", "Ivory Gulls"), ("Pagophila eburnea", "Ivory Gull")]),
    (["Aves", "Charadriiformes", "Laridae"],
     [("Rhodostethia", "Ross's Gulls"), ("Rhodostethia rosea", "Ross's Gull")]),
    (["Aves", "Charadriiformes", "Laridae"],
     [("Xema", "Sabine's Gulls"), ("Xema sabini", "Sabine's Gull")]),
    # Alcids
    (["Aves", "Charadriiformes", "Alcidae", "Cepphus"], [("Cepphus columba", "Pigeon Guillemot")]),
    (["Aves", "Charadriiformes", "Alcidae", "Fratercula"], [("Fratercula corniculata", "Horned Puffin")]),
    (["Aves", "Charadriiformes", "Alcidae", "Fratercula"], [("Fratercula cirrhata", "Tufted Puffin")]),
    (["Aves", "Charadriiformes", "Alcidae"],
     [("Aethia", "Auklets"), ("Aethia cristatella", "Crested Auklet")]),
    (["Aves", "Charadriiformes", "Alcidae", "Aethia"], [("Aethia pusilla", "Least Auklet")]),
    # Loons, shearwaters, cranes
    (["Aves", "Gaviiformes", "Gaviidae", "Gavia"], [("Gavia pacifica", "Pacific Loon")]),
    (["Aves", "Gaviiformes", "Gaviidae", "Gavia"], [("Gavia adamsii", "Yellow-Billed Loon")]),
    (["Aves", "Procellariiformes", "Procellariidae", "Puffinus"],
     [("Puffinus tenuirostris", "Short-Tailed Shearwater")]),
    (["Aves", "Gruiformes"],
     [("Gruidae", "Cranes"), ("Antigone", "Cranes"), ("Antigone canadensis", "Sandhill Crane")]),
]


def node(alias: str, common: str) -> dict:
    return {"value": f"{common} ({alias})", "alias": alias, "isLeaf": True, "children": []}


def child(nodes: list[dict], alias: str) -> dict:
    return next(n for n in nodes if n["alias"] == alias)  # StopIteration = wrong ancestor path


def add(items: list[dict], ancestors: list[str], new: list[tuple[str, str]]) -> None:
    parent = {"children": items}
    for alias in ancestors:
        parent = child(parent["children"], alias)
    for alias, common in new:
        parent["isLeaf"] = False
        assert alias not in {n["alias"] for n in parent["children"]}, f"{alias} already present"
        parent["children"].append(node(alias, common))
        parent = parent["children"][-1]


def main() -> None:
    taxonomy = json.loads((REPO / "transformed_taxonomy.json").read_text())
    for ancestors, new in ADDITIONS:
        add(taxonomy["items"], ancestors, new)
    (REPO / "arctic_taxonomy.json").write_text(json.dumps(taxonomy, indent=2) + "\n")
    print(f"Added {len(ADDITIONS)} species to arctic_taxonomy.json")


if __name__ == "__main__":
    main()
