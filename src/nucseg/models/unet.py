"""U-Net (plan Mục 5, M2). The FIRST model trained — validates the whole pipeline.

OWNER: M2
STATUS: implemented

Reference: Ronneberger, Fischer, Brox, "U-Net: Convolutional Networks for
Biomedical Image Segmentation", MICCAI 2015.

Design constraints:
  * encoder: ConvBlock + ``depth-1`` x Down from nucseg.models.blocks,
    channels = channels_for(base_channels, depth)   (default 32..512)
  * decoder: upsample x2 -> concat skip -> ConvBlock, mirrored
  * padding=1 convs -> output has the SAME H, W as the input (no cropping)
  * final 1x1 conv to ``num_classes``; return logits
  * U-Net++ (M3) and Attention U-Net (M4) should reuse this encoder so that the
    ONLY difference is the decoder/skip design
"""

from __future__ import annotations

import torch
from torch import nn

from nucseg.models import MODELS
from nucseg.models.blocks import ConvBlock, Down, channels_for, upsample_like


class UNetEncoder(nn.Module):
    """Returns the list of feature maps [f0 (H), f1 (H/2), ..., f_{depth-1} (H/2^(depth-1))]."""

    def __init__(
        self, in_channels: int = 3, base_channels: int = 32, depth: int = 5, norm: str = "batch"
    ) -> None:
        super().__init__()
        self.channels = channels_for(base_channels, depth)
        self.stem = ConvBlock(in_channels, self.channels[0], norm)
        self.downs = nn.ModuleList(
            Down(self.channels[i], self.channels[i + 1], norm) for i in range(depth - 1)
        )

    def forward(self, x):
        features = [self.stem(x)]
        for down in self.downs:
            features.append(down(features[-1]))
        return features


@MODELS.register("unet")
class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        base_channels: int = 32,
        depth: int = 5,
        norm: str = "batch",
        bilinear: bool = True,
        **_: object,
    ) -> None:
        super().__init__()
        self.encoder = UNetEncoder(in_channels, base_channels, depth, norm)
        chs = self.encoder.channels
        self.bilinear = bilinear
        self.ups = nn.ModuleList()
        self.convs = nn.ModuleList()
        for i in reversed(range(depth - 1)):
            if bilinear:
                self.ups.append(nn.Conv2d(chs[i + 1], chs[i], 1))
            else:
                self.ups.append(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2))
            self.convs.append(ConvBlock(2 * chs[i], chs[i], norm))
        self.head = nn.Conv2d(chs[0], num_classes, 1)

    def forward(self, x):
        features = self.encoder(x)
        out = features[-1]
        skips = reversed(features[:-1])
        for up, conv, skip in zip(self.ups, self.convs, skips):
            out = up(upsample_like(out, skip)) if self.bilinear else up(out)
            out = conv(torch.cat([skip, out], dim=1))
        return self.head(out)
