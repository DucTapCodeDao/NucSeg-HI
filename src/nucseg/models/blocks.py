"""Building blocks shared by FCN / U-Net / U-Net++ / Attention U-Net.

OWNER: M2 (shared), others may add blocks via PR.
STATUS: implemented (repo setup) — standard blocks so every model uses the SAME
conv block, which keeps the architecture comparison fair (plan Mục 4.1).
"""

from __future__ import annotations

import torch
from torch import nn


def norm_layer(kind: str, channels: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if kind == "group":
        return nn.GroupNorm(min(32, channels), channels)
    if kind in ("none", None):
        return nn.Identity()
    raise ValueError(f"Unknown norm {kind!r}")


class ConvBlock(nn.Module):
    """(Conv3x3 -> Norm -> ReLU) x 2, padding=1 so spatial size is preserved."""

    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch", dropout: float = 0.0) -> None:
        super().__init__()
        bias = norm in ("none", None)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=bias),
            norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=bias),
            norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """MaxPool 2x2 then ConvBlock."""

    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch") -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch, norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


def upsample_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Bilinear resize of ``x`` to the spatial size of ``ref``."""
    return nn.functional.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


def channels_for(base: int, depth: int) -> list[int]:
    """[base, 2*base, 4*base, ...] — e.g. base=32, depth=5 -> [32, 64, 128, 256, 512]."""
    return [base * 2**i for i in range(depth)]
