"""FCN with skip connections — baseline (plan Mục 5, M1).

OWNER: M1
STATUS: TODO

Reference: Long, Shelhamer, Darrell, "Fully Convolutional Networks for Semantic
Segmentation", CVPR 2015 (FCN-8s style: fuse score maps from 3 resolutions).

Design constraints (fair comparison, plan Mục 4.1):
  * encoder = the same ConvBlock/Down stack as U-Net (nucseg.models.blocks),
    same ``base_channels`` and ``depth``
  * decoder = 1x1 "score" convs on the last 3 encoder stages, upsample + ADD
    (not concatenate — that is the difference from U-Net), final upsample to input size
  * output raw logits (B, num_classes, H, W)
  * record the parameter count in the results table
"""

from __future__ import annotations

from torch import nn

from nucseg.models import MODELS
from nucseg.utils.notimpl import todo


@MODELS.register("fcn")
class FCN(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_channels: int = 32,
                 depth: int = 5, norm: str = "batch", **_: object) -> None:
        super().__init__()
        raise todo("M1", "FCN")

    def forward(self, x):
        raise todo("M1", "FCN.forward")
