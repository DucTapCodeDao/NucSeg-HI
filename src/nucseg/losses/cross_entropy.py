"""Pixel-wise cross-entropy. OWNER: M5. STATUS: DONE (M5-01)

Notes:
  * honour ``ignore``: per-pixel loss is computed with ``reduction="none"`` and
    averaged over non-ignored pixels only (ignored pixels contribute nothing,
    neither to the numerator nor to the denominator)
  * optional ``class_weights`` (e.g. inverse frequency) — the foreground ratio is
    ~21.6 % (moderate imbalance, plan Mục 2); report whether weights help.
    With weights, the mean is normalised by the sum of the weights of the kept
    pixels (same convention as ``torch.nn.functional.cross_entropy``)
  * if every pixel is ignored the loss is 0 (no NaN), gradient 0
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from nucseg.losses import LOSSES


@LOSSES.register("ce")
class CrossEntropyLoss(nn.Module):
    def __init__(
        self, class_weights: list[float] | None = None, label_smoothing: float = 0.0, **_: object
    ) -> None:
        super().__init__()
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def forward(self, logits, target, ignore=None, batch=None):
        logits = logits.float()  # compute in fp32 under AMP for numerical stability
        weight = None
        if self.class_weights is not None:
            weight = torch.as_tensor(self.class_weights, dtype=logits.dtype, device=logits.device)

        per_pixel = F.cross_entropy(
            logits, target, weight=weight, reduction="none", label_smoothing=self.label_smoothing
        )  # (B, H, W)

        keep = torch.ones_like(per_pixel)
        if ignore is not None:
            keep = (~ignore.bool()).to(per_pixel.dtype)
        # per_pixel is already multiplied by weight[target]; normalise by the same weights
        norm = keep * weight[target] if weight is not None else keep
        return (per_pixel * keep).sum() / norm.sum().clamp_min(1e-8)
