"""Soft Dice loss. OWNER: M5. STATUS: TODO

  dice_c = (2 * sum(p_c * y_c) + smooth) / (sum(p_c) + sum(y_c) + smooth)
  loss   = 1 - mean_c dice_c         (over ``classes``; default excludes background)

Decide + document: per-image vs per-batch reduction, which classes are included
(interior+boundary, or binary nucleus-vs-background), smooth value.
Ignored pixels: zero out both p and y there.
"""

from __future__ import annotations

from torch import nn

from nucseg.losses import LOSSES
from nucseg.utils.notimpl import todo


@LOSSES.register("dice")
class DiceLoss(nn.Module):
    def __init__(self, classes: list[int] | None = None, smooth: float = 1.0,
                 batch_dice: bool = True, **_: object) -> None:
        super().__init__()
        self.classes = classes if classes is not None else [1, 2]
        self.smooth = smooth
        self.batch_dice = batch_dice

    def forward(self, logits, target, ignore=None, batch=None):
        raise todo("M5", "DiceLoss.forward")
