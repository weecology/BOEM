"""Train the flat classifier on non-Gulf crops plus a fraction of one Gulf fold, then score the other fold.

Same recipe production 0139af8c really ran: 45 epochs, batch 4, lr 1e-4 with ReduceLROnPlateau. The batch_size, lr and
workers passed to train() have no effect, because CropModel reads them from config["cropmodel"] (true in production too). Saves logits for the Gulf test crops and
for the non-Gulf validation crops (used only to tune the prior's weight) to geo_priors/transfer/runs/<pool><percent>/.
Usage (1 GPU): python scripts/geo_priors_transfer_train.py <task 0-8> [epochs]
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from deepforest.model import CropModel
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classification import train  # noqa: E402

RUNS = [("none", 0)] + [(pool, pct) for pct in (100, 50, 25, 10) for pool in "AB"]
OUT = Path("/blue/ewhite/b.weinstein/BOEM/geo_priors/transfer")


def run_split(df: pd.DataFrame, pool: str, pct: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Gulf crops added to training, Gulf test crops). The run with no Gulf data is tested on both folds."""
    gulf = df[df.split == "gulf"]
    return gulf[(gulf.fold == pool) & (gulf["rank"] < pct / 100)], gulf[gulf.fold != pool]


class Crops(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = list(paths), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def main(task: int, epochs: int):
    pool, pct = RUNS[task]
    out = OUT / "runs" / (f"{pool}{pct}" if epochs == 45 else f"smoke_{pool}{pct}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    df = pd.read_csv(OUT / "manifest.csv", low_memory=False)
    added, test = run_split(df, pool, pct)
    tr, val = df[df.split == "base_train"], df[df.split == "base_val"]
    # a class seen only in the Gulf needs one validation crop, because CropModel wants identical class folders
    new = added[~added.label.isin(val.label)]
    to_val = new.groupby("label").filter(lambda g: len(g) > 1).drop_duplicates("label")
    tr, val = pd.concat([tr, added.drop(to_val.index)]), pd.concat([val, to_val])
    keep = set(tr.label) & set(val.label)
    tr, val = tr[tr.label.isin(keep)], val[val.label.isin(keep)]
    print(f"run {out.name}: {len(tr):,} train ({len(added)} Gulf, {added.flight.nunique()} flights), {len(val):,} val, "
          f"{len(test):,} Gulf test, {len(keep)} classes; test classes the model cannot name: {sorted(set(test.label) - keep)}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        for name, part in (("train", tr), ("val", val)):
            for label in keep:
                Path(tmp, name, label).mkdir(parents=True)
            for label, path in zip(part.label, part.path):
                Path(tmp, name, label, Path(path).name).symlink_to(path)
        m = CropModel()
        m.create_trainer()
        m.load_from_disk(train_dir=f"{tmp}/train", val_dir=f"{tmp}/val")
        m = train(m, max_epochs=epochs, batch_size=96, workers=int(os.environ["SLURM_CPUS_PER_TASK"]), lr=1e-5)
    m.trainer.save_checkpoint(out / "model.ckpt")

    m = m.eval().cuda()
    logits = {}
    for name, part in (("test", test), ("val", val)):
        loader = torch.utils.data.DataLoader(Crops(part.path, m.get_transform(augmentations=None)), batch_size=256, num_workers=4)
        with torch.no_grad():
            logits[name] = torch.cat([m.forward(x.cuda()).float().cpu() for x in loader]).numpy()
        part.to_csv(out / f"{name}.csv", index=False)
    classes = np.array([c for c, _ in sorted(m.label_dict.items(), key=lambda kv: kv[1])])
    np.savez(out / "logits.npz", classes=classes, **logits)
    for name, part in (("test", test), ("val", val)):
        print(name, "accuracy", (classes[logits[name].argmax(1)] == part.label.to_numpy()).mean().round(4))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 45)
