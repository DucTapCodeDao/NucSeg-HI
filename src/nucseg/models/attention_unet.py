"""Attention U-Net — additive attention gates on the skip connections (plan Mục 5, M4).

OWNER: M4
STATUS: TODO (AttentionGate signature fixed)

Reference: Oktay et al., "Attention U-Net: Learning Where to Look for the
Pancreas", MIDL 2018.

Design constraints:
  * same encoder/decoder as U-Net (reuse UNetEncoder); the ONLY change is that
    each skip feature x is multiplied by alpha = AttentionGate(g=decoder feature, x)
  * keep the attention maps (``self.last_attention``) so M4 can visualise them
    for the report (nice figure!)
"""

from __future__ import annotations

from torch import nn

from nucseg.models import MODELS
from nucseg.utils.notimpl import todo


class AttentionGate(nn.Module):
    """alpha = sigmoid(psi(relu(W_g g + W_x x))), returns x * alpha.

    g: gating signal from the coarser decoder level (upsampled to x's size)
    x: skip connection feature map
    """

    def __init__(self, g_channels: int, x_channels: int, inter_channels: int) -> None:
        super().__init__()
        raise todo("M4", "AttentionGate")

    def forward(self, g, x):
        raise todo("M4", "AttentionGate.forward")


@MODELS.register("attention_unet")
class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_channels: int = 32,
                 depth: int = 5, norm: str = "batch", **_: object) -> None:
        super().__init__()
        self.last_attention: list = []
        raise todo("M4", "AttentionUNet")

    def forward(self, x):
        raise todo("M4", "AttentionUNet.forward")
