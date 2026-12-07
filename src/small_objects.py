"""Small-bird / dense-flock variants of the DINOv3 RetinaNet (see docs/small_object_experiments.md)."""

import torch
from deepforest.models.dinov3 import Dinov3Model
from torch import nn
from torchvision.models.detection.anchor_utils import AnchorGenerator

SMALL_ANCHORS = (16, 32, 64, 128, 256)


class Dinov3FiveLevel(Dinov3Model):
    """Dinov3Model plus a 1/128-scale level, so halved anchors still reach 256 px."""

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = super().forward(x)
        features["feat_4"] = self.fpn_8x(torch.relu(features["feat_3"]))
        return features


def use_small_anchors(model: nn.Module) -> None:
    """Halve the anchors (16 px at stride 8) and add a stride-128 level for the 256 px ones.

    Anchors per location stay at 9, so the heads are unchanged. Not part of the weights:
    detection.load() re-applies it to checkpoints that record "small_anchors".
    """
    channels = model.backbone.out_channels
    fpn_8x = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    nn.init.kaiming_normal_(fpn_8x.weight, mode="fan_out", nonlinearity="relu")
    nn.init.constant_(fpn_8x.bias, 0)
    model.backbone.fpn_8x = fpn_8x.to(model.backbone.fpn_4x.weight.device)
    model.backbone.__class__ = Dinov3FiveLevel
    sizes = tuple((s, int(s * 2 ** (1 / 3)), int(s * 2 ** (2 / 3))) for s in SMALL_ANCHORS)
    model.anchor_generator = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))


def use_batch_loss_norm(model: nn.Module) -> None:
    """Divide the RetinaNet losses by the positive anchors of the whole per-GPU batch.

    torchvision divides each tile's loss by that tile's own positives and then averages tiles,
    so a bird in a 50-bird tile gets ~1/50 the weight of a lone bird. Training-only: it does not
    affect inference. It also changes val_classification, which is then not comparable to other runs.
    """
    per_tile_loss = model.head.compute_loss

    def compute_loss(targets, head_outputs, anchors, matched_idxs):
        positives = [(m >= 0).sum() for m in matched_idxs]
        total = sum(positives).clamp(min=1)
        losses = [
            per_tile_loss([t], {k: v[i : i + 1] for k, v in head_outputs.items()}, [a], [m])
            for i, (t, a, m) in enumerate(zip(targets, anchors, matched_idxs))
        ]
        return {k: sum(loss[k] * n.clamp(min=1) for loss, n in zip(losses, positives)) / total for k in losses[0]}

    model.head.compute_loss = compute_loss
