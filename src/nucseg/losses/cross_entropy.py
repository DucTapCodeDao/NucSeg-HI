"""Pixel-wise cross-entropy. OWNER: M5. STATUS: TODO

Notes:
  * honour ``ignore``: either set target to ``ignore_index`` where ignore is True,
    or compute per-pixel loss and average over non-ignored pixels only
  * optional ``class_weights`` (e.g. inverse frequency) — the foreground ratio is
    ~21.6 % (moderate imbalance, plan Mục 2); report whether weights help
"""

from __future__ import annotations

from torch import nn

from nucseg.losses import LOSSES
from nucseg.utils.notimpl import todo


@LOSSES.register("ce")
class CrossEntropyLoss(nn.Module):
    def __init__(self, class_weights: list[float] | None = None, label_smoothing: float = 0.0,
                 **_: object) -> None:
        super().__init__()
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def forward(self, logits, target, ignore=None, batch=None):
        raise todo("M5", "CrossEntropyLoss.forward")
