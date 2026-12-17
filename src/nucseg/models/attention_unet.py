"""Attention U-Net — additive attention gates on the skip connections (plan Mục 5, M4).

OWNER: M4
STATUS: implemented

Reference: Oktay et al., "Attention U-Net: Learning Where to Look for the
Pancreas", MIDL 2018.

Design constraints:
  * same encoder/decoder as U-Net (reuse UNetEncoder); the ONLY change is that
    each skip feature x is multiplied by alpha = AttentionGate(g=decoder feature, x)
  * keep the attention maps (``self.last_attention``) so M4 can visualise them
    for the report (nice figure!)
"""

from __future__ import annotations

import torch
from torch import nn

from nucseg.models import MODELS
from nucseg.models.blocks import ConvBlock, norm_layer, upsample_like
from nucseg.models.unet import UNetEncoder


class AttentionGate(nn.Module):
    """alpha = sigmoid(psi(relu(W_g g + W_x x))), returns x * alpha.

    g: gating signal from the coarser decoder level (upsampled to x's size)
    x: skip connection feature map
    """

    def __init__(
        self,
        g_channels: int,
        x_channels: int,
        inter_channels: int,
        norm: str = "batch",
    ) -> None:
        super().__init__()
        bias = norm in ("none", None)
        self.w_g = nn.Sequential(
            nn.Conv2d(g_channels, inter_channels, kernel_size=1, bias=bias),
            norm_layer(norm, inter_channels),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(x_channels, inter_channels, kernel_size=1, bias=bias),
            norm_layer(norm, inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=bias),
            norm_layer(norm, 1),
        )
        self.relu = nn.ReLU(inplace=True)
        self.last_alpha: torch.Tensor | None = None

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[-2:] != x.shape[-2:]:
            g = upsample_like(g, x)
        alpha = torch.sigmoid(self.psi(self.relu(self.w_g(g) + self.w_x(x))))
        self.last_alpha = alpha.detach()
        return x * alpha


@MODELS.register("attention_unet")
class AttentionUNet(nn.Module):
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
        self.gates = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.convs = nn.ModuleList()
        for i in reversed(range(depth - 1)):
            inter_ch = max(chs[i] // 2, 1)
            self.gates.append(AttentionGate(chs[i + 1], chs[i], inter_ch, norm=norm))
            if bilinear:
                self.ups.append(nn.Conv2d(chs[i + 1], chs[i], 1))
            else:
                self.ups.append(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2))
            self.convs.append(ConvBlock(2 * chs[i], chs[i], norm))
        self.head = nn.Conv2d(chs[0], num_classes, 1)
        self.last_attention: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        out = features[-1]
        self.last_attention = []
        skips = reversed(features[:-1])
        for gate, up, conv, skip in zip(self.gates, self.ups, self.convs, skips, strict=True):
            gated_skip = gate(out, skip)
            assert gate.last_alpha is not None
            self.last_attention.append(gate.last_alpha)
            out = up(upsample_like(out, skip)) if self.bilinear else up(out)
            out = conv(torch.cat([gated_skip, out], dim=1))
        return self.head(out)
