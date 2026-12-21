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

import torch
from torch import nn

from nucseg.models import MODELS

# from nucseg.utils.notimpl import todo
from nucseg.models.blocks import upsample_like
from nucseg.models.unet import UNetEncoder


@MODELS.register("fcn")
class FCN(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        base_channels: int = 32,
        depth: int = 5,
        norm: str = "batch",
        **_: object,
    ) -> None:
        super().__init__()
        if depth < 3:
            raise ValueError(f"FCN requires depth >= 3 to fuse 3 stages, got {depth}")

        self.encoder = UNetEncoder(in_channels, base_channels, depth, norm)
        c_low, c_mid, c_deep = self.encoder.channels[-3:]

        self.score_low = nn.Conv2d(c_low, num_classes, kernel_size=1)
        self.score_mid = nn.Conv2d(c_mid, num_classes, kernel_size=1)
        self.score_deep = nn.Conv2d(c_deep, num_classes, kernel_size=1)

    def forward(self, x) -> torch.Tensor:
        features = self.encoder(x)
        f_low, f_mid, f_deep = features[-3:]

        out = self.score_deep(f_deep)
        out = upsample_like(out, f_mid) + self.score_mid(f_mid)
        out = upsample_like(out, f_low) + self.score_low(f_low)

        return upsample_like(out, x)
