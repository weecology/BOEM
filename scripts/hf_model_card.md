---
library_name: deepforest
license: other
license_name: dinov3-license
license_link: https://ai.meta.com/resources/models-and-libraries/dinov3-license/
base_model: facebook/dinov3-vitl16-pretrain-lvd1689m
pipeline_tag: object-detection
tags:
- object-detection
- aerial-imagery
- ecology
- seabirds
- marine-mammals
- deepforest
- retinanet
- dinov3
---

# DeepForest marine biodiversity detector

A single-class ("Object") detector for animals in high-resolution aerial survey imagery of coastal and offshore waters: seabirds, waterfowl, marine mammals, sea turtles, and large fish. It finds animals; it does not identify species. It is the detection stage of the [BOEM aerial survey pipeline](https://github.com/weecology/BOEM), where a separate classifier labels each box.

It is a RetinaNet with a DINOv3 ViT-L/16 backbone and anchors down to 16 px.

## Usage

The DINOv3 backbone is on DeepForest `main` and not yet in a PyPI release:

```bash
pip install git+https://github.com/weecology/DeepForest.git
```

This model adds a fifth feature level so that it can use 16 px anchors. DeepForest does not build that itself, so `load_model` cannot load this repository. Use this instead:

```python
import json

import torch
from deepforest import main
from deepforest.models.dinov3 import Dinov3Model
from deepforest.models.retinanet_dinov3 import RetinaNetDinov3Hub
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torchvision.models.detection.anchor_utils import AnchorGenerator

REPO = "weecology/deepforest-marine-biodiversity"


class Dinov3FiveLevel(Dinov3Model):
    def forward(self, x):
        features = super().forward(x)
        features["feat_4"] = self.fpn_8x(torch.relu(features["feat_3"]))
        return features


def load_marine_model(revision="main"):
    with open(hf_hub_download(REPO, "config.json", revision=revision)) as f:
        net = RetinaNetDinov3Hub(**json.load(f))
    channels = net.backbone.out_channels
    net.backbone.fpn_8x = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    net.backbone.__class__ = Dinov3FiveLevel
    sizes = tuple((s, int(s * 2 ** (1 / 3)), int(s * 2 ** (2 / 3))) for s in (16, 32, 64, 128, 256))
    net.anchor_generator = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))
    net.load_state_dict(load_file(hf_hub_download(REPO, "model.safetensors", revision=revision)))

    model = main.deepforest()
    model.model = net.eval()
    model.set_labels({"Object": 0})
    return model


model = load_marine_model()
boxes = model.predict_tile(path="frame.jpg", patch_size=1000, patch_overlap=0)
```

## Score threshold

The threshold is 0.65, set in `config.json`. That is what the BOEM pipeline runs at. Do not reuse a threshold tuned on an earlier version of this model.

## Training

| | |
|---|---|
| Checkpoint | `e2bc547c610a4154b8dfd19cda35de5f` epoch 14 |
| Initialised from | A general bird detector (DINOv3 ViT-L/16) trained without the BOEM evaluation flights |
| Data | USGS and BOEM aerial surveys |
| Training | 15 epochs, SGD with a cosine schedule, 1000 px inputs; rotation, flip and scale augmentation |

## Evaluation

A predicted box counts as a match at IoU ≥ 0.3.

**Zero-shot** (two survey flights withheld from training, 648 fully reviewed frames, 1,229 annotated animals):

| Detector | Score threshold | Box recall | Box precision |
|---|---|---|---|
| This model | 0.65 | **67.0%** | **90.3%** |
| Previous BOEM production detector (ResNet-50) | 0.60 | 66.2% | 88.5% |

**Validation** (images from the same surveys as the training data): 93.7% box recall at 95% precision. This is likely a little optimistic, because the initial weights were selected partly on some of these images.

The ResNet-50 detector above is the one the BOEM pipeline used before this model; it was not published here.

## Limitations

- About a third of animals on unseen flights are missed at 0.65.
- Glint, foam, buoys and small objects on boat decks cause false positives. The BOEM pipeline removes land frames with a separate filter.
- It is about 2.3 times slower than the earlier ResNet-50 model.
- Trained on downward-looking RGB frames at survey altitude. Results on other sensors, altitudes, or regions are untested.

## Versions

| Date | Checkpoint | Notes |
|---|---|---|
| 2026-06-18 | `19022856f861432485a1d3911d85e967` | ResNet-50. First release. |
| 2026-11 | `1968e962113f4c57bc6bf5f07fae1b25` epoch 29 | ResNet-50, retrained with the July 2026 survey review. |
| 2026-12 | `e2bc547c610a4154b8dfd19cda35de5f` epoch 14 | DINOv3, 16 px anchors. BOEM 1.1. |

To keep using the previous ResNet-50 version, use `load_model` with `revision="029369d871d2ddd5cf64f5e3ed29fd733d674550"`.

## License

The weights are derived from Meta's DINOv3 and are subject to the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), a copy of which is in [DINOV3_LICENSE.md](DINOV3_LICENSE.md).
