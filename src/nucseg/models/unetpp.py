"""U-Net++ — nested, dense skip connections (plan Mục 5, M3).

OWNER: M3
STATUS: TODO

Reference: Zhou et al., "UNet++: A Nested U-Net Architecture for Medical Image
Segmentation", DLMIA 2018.

Design constraints:
  * reuse nucseg.models.unet.UNetEncoder (same encoder as U-Net -> fair)
  * nodes X^{i,j} = ConvBlock(concat(X^{i,0..j-1}, up(X^{i+1,j-1})))
  * ``deep_supervision``: if True, average the 1x1 heads on X^{0,1..depth-1}
    during training; at eval return the last head (or the average — document it)
  * forward() must return a single logits tensor (B, num_classes, H, W) so the
    common trainer works unchanged
  * count parameters: U-Net++ is larger than U-Net at the same base_channels —
    mention it in the analysis
"""

from __future__ import annotations

import torch
from torch import nn

from nucseg.models import MODELS
from nucseg.models.blocks import ConvBlock, upsample_like
from nucseg.models.unet import UNetEncoder
from nucseg.utils.notimpl import todo


@MODELS.register("unetpp")
class UNetPlusPlus(nn.Module):
    """Average supervised heads in training and use the final head in evaluation."""

    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_channels: int = 32,
                 depth: int = 5, norm: str = "batch", deep_supervision: bool = False,
                 **_: object) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("U-Net++ requires at least two encoder levels")

        self.encoder = UNetEncoder(in_channels, base_channels, depth, norm)
        channels = self.encoder.channels
        self.deep_supervision = deep_supervision
        self.columns = nn.ModuleList()
        for j in range(1, depth):
            # X[i,j] combines j same-resolution skips with X[i+1,j-1].
            column = nn.ModuleList()
            for i in range(depth - j):
                inputs = j * channels[i] + channels[i + 1]
                column.append(ConvBlock(inputs, channels[i], norm))
            self.columns.append(column)

        num_heads = depth - 1 if deep_supervision else 1
        self.heads = nn.ModuleList(nn.Conv2d(channels[0], num_classes, 1)
                                   for _ in range(num_heads))
        return

        raise todo("M3", "UNetPlusPlus")

    def forward(self, x):
        # Each row starts at the encoder and grows one node per decoder column.
        rows = [[feature] for feature in self.encoder(x)]
        for column in self.columns:
            # Visit shallow rows first so the deeper row still ends at j-1.
            for i, block in enumerate(column):
                up = upsample_like(rows[i + 1][-1], rows[i][0])
                rows[i].append(block(torch.cat([*rows[i], up], dim=1)))

        if self.training and self.deep_supervision:
            logits = [head(rows[0][j]) for j, head in enumerate(self.heads, start=1)]
            return torch.stack(logits).mean(dim=0)
        return self.heads[-1](rows[0][-1])

        raise todo("M3", "UNetPlusPlus.forward")
