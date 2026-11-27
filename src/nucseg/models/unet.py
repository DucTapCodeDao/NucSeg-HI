"""U-Net (plan Mục 5, M2). The FIRST model trained — validates the whole pipeline.

OWNER: M2
STATUS: TODO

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

from torch import nn

from nucseg.models import MODELS
from nucseg.utils.notimpl import todo


class UNetEncoder(nn.Module):
    """Returns the list of feature maps [f0 (H), f1 (H/2), ..., f_{depth-1} (H/2^(depth-1))]."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32, depth: int = 5,
                 norm: str = "batch") -> None:
        super().__init__()
        raise todo("M2", "UNetEncoder")

    def forward(self, x):
        raise todo("M2", "UNetEncoder.forward")


@MODELS.register("unet")
class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_channels: int = 32,
                 depth: int = 5, norm: str = "batch", bilinear: bool = True, **_: object) -> None:
        super().__init__()
        raise todo("M2", "UNet")

    def forward(self, x):
        raise todo("M2", "UNet.forward")
