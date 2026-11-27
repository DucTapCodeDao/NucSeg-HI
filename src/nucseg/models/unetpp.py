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

from torch import nn

from nucseg.models import MODELS
from nucseg.utils.notimpl import todo


@MODELS.register("unetpp")
class UNetPlusPlus(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_channels: int = 32,
                 depth: int = 5, norm: str = "batch", deep_supervision: bool = False,
                 **_: object) -> None:
        super().__init__()
        raise todo("M3", "UNetPlusPlus")

    def forward(self, x):
        raise todo("M3", "UNetPlusPlus.forward")
