"""Arm D: merge the three review passes of a round into labels.csv (round 1 onward).

pass1_boxes.csv  pass 1 verdict per box (Animal / Uncertain / FalsePositive, 150 px contact sheets)
pass2_queue.csv  pass 2 verdict for pass-1 Uncertain boxes (3x zoom): Animal, Context, FalsePositive, Uncertain
pass3.csv        pass 3 code per context tile (sheet k, tile i = row k*25+i of pass3_queue.csv):
                 B beluga, S seal, A bird, W marine mammal (species unclear), F false positive, U uncertain
Boxes in a flock frame (left out of pass 3, see arctic_llm_arm_pass3.py) take the verdict and species of that frame
in flocks.csv (image_path, verdict, species: one judgement per flock overview); without flocks.csv (round 1)
the single flock frame is birds.

    uv run python scripts/arctic_llm_arm_labels.py round_1
"""
import sys
from pathlib import Path

import pandas as pd

R = Path("/blue/ewhite/b.weinstein/BOEM/arctic/experiments/llm_arm") / sys.argv[1]
CODES = {"B": ("Animal", "Delphinapterus leucas"), "S": ("Animal", "Phocidae"), "A": ("Animal", "Aves"),
         "W": ("Animal", "Mammalia"), "F": ("FalsePositive", ""), "U": ("Uncertain", "")}

b = pd.read_csv(R / "pass1_boxes.csv")
b["verdict"], b["species"], b["source"] = b.pass1, "", "pass1"
p2 = pd.read_csv(R / "pass2_queue.csv").set_index("box_id").pass2
m = b.box_id.isin(p2.index)
b.loc[m, "verdict"] = b.loc[m, "box_id"].map(p2).replace({"Context": "Animal"})
b.loc[m, "source"] = "pass2"
q = pd.read_csv(R / "pass3_queue.csv")
codes = [(int(s) * 25 + int(c[:-1]), c[-1]) for s, row in pd.read_csv(R / "pass3.csv", dtype=str).values for c in row.split()]
assert len(codes) == len(q), (len(codes), len(q))
v = pd.DataFrame([(q.box_id[i], *CODES[c]) for i, c in codes], columns=["box_id", "v", "sp"]).set_index("box_id")
m = b.box_id.isin(v.index)
b.loc[m, "verdict"], b.loc[m, "species"], b.loc[m, "source"] = b.loc[m, "box_id"].map(v.v), b.loc[m, "box_id"].map(v.sp), "pass3"
flock = (b.verdict == "Animal") & (b.source != "pass3")
if (R / "flocks.csv").exists():
    f = pd.read_csv(R / "flocks.csv").fillna("").set_index("image_path")
    assert set(b[flock].image_path) == set(f.index), (set(b[flock].image_path), set(f.index))
    b.loc[flock, "verdict"] = b.loc[flock, "image_path"].map(f.verdict)
    b.loc[flock, "species"] = b.loc[flock, "image_path"].map(f.species)
else:
    assert b[flock].image_path.nunique() == 1, b[flock].image_path.unique()
    b.loc[flock, "species"] = "Aves"
b.loc[flock, "source"] = "flock"
b.drop(columns=["pass1"]).to_csv(R / "labels.csv", index=False)
print(b.groupby(["verdict", "source"]).size(), b[b.verdict == "Animal"].species.value_counts(), sep="\n")
