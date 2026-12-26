"""Combined detector training: the manual reset that makes a new general detector for every project.

Trains on every project's labels (scripts/prepare_USGS.py writes the split files) from the BOEM-clean general
bird detector, backbone included. The defaults are the recipe of the production detector. Submit with
slurm/submit_combined_detector.sh. To adapt the current detector to one project's labels instead, use
scripts/project_finetune.py.
"""
from deepforest import main
import pandas as pd
import os
from pytorch_lightning.loggers import CometLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning import Callback
import torch
import argparse
import tempfile
from contextlib import nullcontext
from deepforest import visualize
from deepforest import augmentations as df_aug
from deepforest.callbacks import ImagesCallback
from omegaconf import OmegaConf
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import detection, small_objects  # noqa: E402
import kornia.augmentation as K

# Register RandomAffine so it can be referenced from the augmentations config.
df_aug._SUPPORTED_TRANSFORMS["RandomAffine"] = (
    K.RandomAffine, {"degrees": 0, "scale": (0.9, 1.1), "p": 0.2}
)

CROPS = "/blue/ewhite/b.weinstein/BOEM/training/crops"
BIRD_DETECTOR = "/blue/ewhite/b.weinstein/bird_detector_retrain/scale_experiments/runs/B1_boem_clean/54023561/bird-05-0.645.ckpt"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--train-csv", default=f"{CROPS}/train_max_empty_0_10.csv")
parser.add_argument("--val-csv", default=f"{CROPS}/test_max_empty_0_25.csv")
parser.add_argument("--zero-shot-csv", default=f"{CROPS}/zero_shot.csv")
parser.add_argument("--init-checkpoint", default=BIRD_DETECTOR,
                    help="Lightning checkpoint whose full state_dict initialises the model, loaded strictly before "
                         "the small anchors are added.")
parser.add_argument("--weights", default="facebook/dinov3-vitl16-pretrain-lvd1689m",
                    help="HF repo the init checkpoint was built from.")
parser.add_argument("--input-size", type=int, default=1000,
                    help="Resize tiles to this many px inside the model. Recorded in every checkpoint.")
parser.add_argument("--batch_size", type=int, default=16, help="Per GPU")
parser.add_argument("--workers", type=int, default=10)
parser.add_argument("--lr", type=float, default=0.02)
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--precision", default="bf16-mixed")
parser.add_argument("--gradient-clip", type=float, default=1.0)
parser.add_argument("--checkpoint-root", default="/blue/ewhite/b.weinstein/BOEM/training/checkpoints/combined",
                    help="Checkpoints go to <root>/<comet id>/, one per epoch.")
parser.add_argument("--exp-name", default="combined_detector", help="Comet experiment name")
parser.add_argument("--n-log-images", type=int, default=20,
                    help="Validation/zero-shot images to log with predictions (1 GPU only).")
parser.add_argument("--smoke", type=int, default=None,
                    help="Plumbing test: N random tiles each from train / val / zero-shot, 3 epochs, scratch dir.")
args = parser.parse_args()
exp_name = args.exp_name
batch_size = args.batch_size
workers = args.workers
savedir = root_dir = CROPS
train_csv_path, test_csv_path = args.train_csv, args.val_csv
train = pd.read_csv(train_csv_path, low_memory=False)
test = pd.read_csv(test_csv_path, low_memory=False)

# Smoke test: N random tiles per split, written to a scratch dir (never over the real split files).
smoke_zeroshot_csv = None
if args.smoke is not None:
    smoke_dir = tempfile.mkdtemp(prefix="usgs_smoke_")
    def _tiles(df, n):
        keep = pd.Series(df.image_path.unique()).sample(min(n, df.image_path.nunique()), random_state=0)
        return df[df.image_path.isin(keep)].copy()
    train, test = _tiles(train, args.smoke), _tiles(test, args.smoke)
    train_csv_path, test_csv_path = f"{smoke_dir}/train.csv", f"{smoke_dir}/val.csv"
    train.to_csv(train_csv_path, index=False)
    test.to_csv(test_csv_path, index=False)
    smoke_zeroshot_csv = f"{smoke_dir}/zero_shot.csv"
    _tiles(pd.read_csv(args.zero_shot_csv, low_memory=False), args.smoke).to_csv(
        smoke_zeroshot_csv, index=False)
    # 3 epochs so the every-3rd-epoch box-metric validation runs too.
    args.epochs, args.n_log_images = 3, 2
    print(f"SMOKE: {args.smoke} tiles per split in {smoke_dir}, 3 epochs")

# Print the number of empty images in train and test sets
print("Number of empty images in train set:", train["empty_image"].sum())
print("Number of empty images in test set:", test["empty_image"].sum())

# Initalize Deepforest model
# score_thresh must be set via config_args here: it is baked into the torchvision
# RetinaNet at model construction. Assigning m.config["score_thresh"] after this
# point updates only the dict, not the live model.
m = main.deepforest(config_args={
    "architecture": "retinanet_dinov3",
    "model": {"name": args.weights, "revision": "main"},
    "num_classes": 1,
    "label_dict": {"Object": 0},
    "score_thresh": 0.4,
})
# Before the small anchors: their extra FPN conv is not in the checkpoint and starts fresh.
state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
print(f"Loaded {args.init_checkpoint}: {m.load_state_dict(state, strict=True)}")
small_objects.use_small_anchors(m.model)
detection.set_input_size(m, args.input_size)
print(f"Input resize {detection.input_size(m)}, anchors {m.model.anchor_generator.sizes}")
m.label_dict = {"Object":0}
m.numeric_to_label_dict = {0:"Object"}

m.config["train"]["csv_file"] = train_csv_path
m.config["train"]["root_dir"] = root_dir
m.config["train"]["fast_dev_run"] = False
m.config["validation"]["csv_file"] = test_csv_path
m.config["validation"]["root_dir"] = root_dir
m.config["batch_size"] = batch_size
m.config["train"]["epochs"] = args.epochs
m.config["workers"] = workers
m.config["validation"]["val_accuracy_interval"] = 3
# Skip per-row PIL.Image.open()-based coordinate check. Our bboxes are clean
# (verified via prepare_USGS bucket-split), and at ~1M annotation rows the
# check takes hours of pure I/O on Lustre with no findings.
m.config["train"]["validate_coordinates"] = False
m.config["validation"]["validate_coordinates"] = False
m.config["train"]["lr"] = args.lr
m.config["train"]["optimizer"]["type"] = "SGD"
m.config["train"]["optimizer"]["weight_decay"] = 0.0
m.config["train"]["scheduler"]["type"] = "cosine"
m.config["train"]["scheduler"]["params"]["T_max"] = args.epochs
m.config["train"]["scheduler"]["params"]["eta_min"] = 1e-5
m.config["matmul_precision"] = "high"
m.config["precision"] = args.precision

# Augmentations (kornia-based in DeepForest >=2.1). Aligned with the bird detector's
selected_augs = []
selected_augs.append({"Rotate": {"degrees": 15, "p": 0.5}})
selected_augs.append({"HorizontalFlip": {"p": 0.5}})
selected_augs.append({"VerticalFlip": {"p": 0.3}})
selected_augs.append({"RandomAffine": {"degrees": 0, "scale": (0.9, 1.1), "p": 0.3}})

m.config = OmegaConf.merge(m.config, {"train": {"augmentations": selected_augs}})

comet_logger = CometLogger(project_name="BOEM", workspace="bw4sz")
comet_logger.experiment.add_tag("detection")
comet_logger.experiment.set_name(exp_name + ("_smoke" if args.smoke is not None else ""))
if args.smoke is not None:
    comet_logger.experiment.add_tag("smoke")
comet_logger.experiment.log_parameter("exp_name", exp_name)

# Log the devices
devices = torch.cuda.device_count()
comet_logger.experiment.log_parameter("devices", devices)
comet_logger.experiment.log_parameters(vars(args))

# Log data sizes
comet_logger.experiment.log_parameter("train_size", train.shape[0])
comet_logger.experiment.log_parameter("test_size", test.shape[0])


def comet_context(name):
    """DDP-safe Comet logging context.

    On non-zero ranks PyTorch-Lightning hands back a dummy experiment whose
    context_manager() returns None (not a context manager), which crashes a bare
    ``with comet_logger.experiment.context_manager(...)``. Fall back to a no-op so
    every rank still executes the collective validate()/fit() calls in the body.
    """
    cm = comet_logger.experiment.context_manager(name)
    return cm if cm is not None else nullcontext()


# Run id for checkpoint paths. Real Comet experiment id on rank 0; on non-zero DDP
# ranks experiment.id is a dummy (not a str), so fall back to the SLURM job id so all
# workers agree on a clean directory name (only rank 0 actually writes checkpoints).
_run_id = comet_logger.experiment.id
if not isinstance(_run_id, str):
    _run_id = os.environ.get("SLURM_JOB_ID", "local")


def _log_prediction_images(model, ann_df, image_root, context, n_images, tmpdir):
    """Run predict_image on n sample non-empty images and log overlays to Comet."""
    if ann_df is None or ann_df.empty:
        return
    if devices > 1:
        # predict_image goes through the DDP trainer: one image leaves the other ranks with an
        # empty DataLoader, which raises on those ranks and deadlocks rank 0 (job 52507234).
        print(f"Skipping {context} prediction images on {devices} GPUs (single-image predict is not DDP-safe)")
        return
    if "empty_image" in ann_df.columns:
        candidates = ann_df[~ann_df["empty_image"]]
    else:
        candidates = ann_df
    if candidates.empty:
        return
    image_paths = candidates["image_path"].drop_duplicates()
    image_paths = image_paths.sample(n=min(n_images, len(image_paths)), random_state=42)
    for image_path in image_paths:
        full_path = os.path.join(image_root, image_path)
        if not os.path.exists(full_path):
            continue
        prediction = model.predict_image(path=full_path)
        if prediction is None or prediction.empty:
            continue
        gt = candidates[candidates["image_path"] == image_path]
        try:
            visualize.plot_results(
                prediction,
                ground_truth=gt if not gt.empty else None,
                image=full_path,
                savedir=tmpdir,
                show=False,
            )
        except Exception as e:
            print(f"Failed to plot {image_path}: {e}")
            continue
        basename = os.path.splitext(os.path.basename(image_path))[0]
        # plot_results saves as <basename>.png by default
        saved = os.path.join(tmpdir, f"{basename}.png")
        if not os.path.exists(saved):
            # fall back to any file containing the stem
            matches = [
                f for f in os.listdir(tmpdir)
                if f.startswith(basename) and f.endswith(".png")
            ]
            saved = os.path.join(tmpdir, matches[0]) if matches else None
        if saved and os.path.exists(saved):
            comet_logger.experiment.log_image(
                saved,
                name=f"{context}_{os.path.basename(image_path)}",
                metadata={"context": context, "image_path": image_path},
            )


# Pre-training zero-shot evaluation: metrics + sample prediction images on held-out flights
zeroshot_csv = smoke_zeroshot_csv or args.zero_shot_csv
zero_shot_df = pd.read_csv(zeroshot_csv, low_memory=False) if os.path.exists(zeroshot_csv) else None
if zero_shot_df is not None and "empty_image" not in zero_shot_df.columns:
    zero_shot_df["empty_image"] = (
        (zero_shot_df["xmin"] == 0)
        & (zero_shot_df["xmax"] == 0)
        & (zero_shot_df["ymin"] == 0)
        & (zero_shot_df["ymax"] == 0)
    )

with comet_context("zero_shot_pretraining"):
    m.config["validation"]["csv_file"] = zeroshot_csv
    m.config["validation"]["root_dir"] = savedir
    # Force interval=1 so the one-shot validate() at epoch 0 actually computes
    # box metrics (DeepForest gates _compute_epoch_metrics on (epoch+1) % interval == 0).
    _saved_val_interval = m.config["validation"]["val_accuracy_interval"]
    m.config["validation"]["val_accuracy_interval"] = 1
    _zs_strategy = "ddp" if devices > 1 else "auto"
    m.create_trainer(
        logger=comet_logger, accelerator="gpu", strategy=_zs_strategy,
        num_nodes=1, devices=devices, fast_dev_run=False,
    )
    pre_zero_shot_results = m.trainer.validate(m)
    m.config["validation"]["val_accuracy_interval"] = _saved_val_interval
    pre_zero_shot_metrics = pre_zero_shot_results[0] if pre_zero_shot_results else {}
    print("\nZero-shot evaluation (pre-training):")
    print(f"  Box Precision: {pre_zero_shot_metrics.get('box_precision', 'N/A')}")
    print(f"  Box Recall: {pre_zero_shot_metrics.get('box_recall', 'N/A')}")
    print(f"  Empty Frame Accuracy: {pre_zero_shot_metrics.get('empty_frame_accuracy', 'N/A')}")
    if zero_shot_df is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _log_prediction_images(
                m, zero_shot_df, savedir,
                context="zero_shot_pretraining",
                n_images=args.n_log_images,
                tmpdir=tmpdir,
            )

# Restore validation config for training
m.config["validation"]["csv_file"] = test_csv_path
m.config["validation"]["root_dir"] = root_dir

callbacks = []


class RecordInputSize(Callback):
    """Store the resize scale in each checkpoint; detection.load() re-applies it."""

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["input_size"] = args.input_size
        checkpoint["small_anchors"] = True


callbacks.append(RecordInputSize())

class SafeImagesCallback(ImagesCallback):
    """DeepForest's ImagesCallback crashes (no image_path column) on an epoch with no
    predictions above score_thresh, e.g. an untrained DINOv3 head early in training."""

    def _log_last_predictions(self, trainer, pl_module):
        if not any(len(p) for p in pl_module.predictions):
            pl_module.print("No predictions above score_thresh this epoch; skipping prediction images")
            return
        super()._log_last_predictions(trainer, pl_module)


images_save_dir = tempfile.mkdtemp(prefix="deepforest_images_")
callbacks.append(
    SafeImagesCallback(
        save_dir=images_save_dir,
        prediction_samples=5,
        dataset_samples=5,
        every_n_epochs=5,
        select_random=True,
    )
)

checkpoint_dir = (f"{smoke_dir}/checkpoints" if args.smoke is not None
                  else f"{args.checkpoint_root}/{_run_id}")
os.makedirs(checkpoint_dir, exist_ok=True)
callbacks.append(
    ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="epoch{epoch:02d}-val_cls{val_classification:.4f}",
        auto_insert_metric_name=False,
        save_top_k=-1,
        monitor="val_classification",
        mode="min",
        every_n_epochs=1,
        save_last=True,
    )
)

# Single-GPU: "auto" avoids the DDP wrapper overhead that "ddp" pays even at nranks=1.
strategy = "ddp" if devices > 1 else "auto"
m.create_trainer(
    logger=comet_logger, accelerator="gpu", strategy=strategy,
    num_nodes=1, devices=devices, fast_dev_run=False,
    callbacks=callbacks, gradient_clip_val=args.gradient_clip,
)

m.trainer.fit(m)

# Save the model
m.trainer.save_checkpoint(f"{checkpoint_dir}.pl")

# Post-training validation prediction images (in-distribution errors)
with comet_context("validation_predictions"):
    with tempfile.TemporaryDirectory() as tmpdir:
        _log_prediction_images(
            m, test, root_dir,
            context="validation_post_training",
            n_images=args.n_log_images,
            tmpdir=tmpdir,
        )

# Zero-shot evaluation on held-out flights (generalization to unseen flights)
with comet_context("zero_shot_evaluation"):
    m.config["validation"]["csv_file"] = zeroshot_csv
    m.config["validation"]["root_dir"] = savedir
    _saved_val_interval = m.config["validation"]["val_accuracy_interval"]
    m.config["validation"]["val_accuracy_interval"] = 1
    _zs_strategy = "ddp" if devices > 1 else "auto"
    m.create_trainer(logger=comet_logger, accelerator="gpu", strategy=_zs_strategy, num_nodes=1, devices=devices, fast_dev_run=False)
    zero_shot_results = m.trainer.validate(m)
    m.config["validation"]["val_accuracy_interval"] = _saved_val_interval
    zero_shot_metrics = zero_shot_results[0] if zero_shot_results else {}
    print("\nZero-shot evaluation results (post-training):")
    print(f"  Box Precision: {zero_shot_metrics.get('box_precision', 'N/A')}")
    print(f"  Box Recall: {zero_shot_metrics.get('box_recall', 'N/A')}")
    print(f"  Empty Frame Accuracy: {zero_shot_metrics.get('empty_frame_accuracy', 'N/A')}")
    if zero_shot_df is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _log_prediction_images(
                m, zero_shot_df, savedir,
                context="zero_shot_post_training",
                n_images=args.n_log_images,
                tmpdir=tmpdir,
            )
