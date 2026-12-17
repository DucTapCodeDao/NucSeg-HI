"""Soft Dice loss (Milletari et al., V-Net, 3DV 2016). OWNER: M5. STATUS: DONE (M5-02)

  dice_c = (2 * sum(p_c * y_c) + smooth) / (sum(p_c) + sum(y_c) + smooth)
  loss   = 1 - mean_c dice_c         (over ``classes``; default excludes background)

Decisions (documented for the report, section 05):
  * ``classes`` default [1, 2]: interior + boundary, background excluded (it
    dominates ~78 % of pixels and would make Dice trivially high)
  * ``batch_dice=True`` (default): sums over the whole batch before the ratio,
    so crops with no nuclei do not produce an unstable per-image Dice;
    ``batch_dice=False`` computes Dice per image then averages over images
  * ``smooth=1.0``: avoids 0/0 (NaN) when a class is absent from prediction and target
  * p = softmax(logits); ignored pixels: zero out both p and y there
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import nn

from nucseg.losses import LOSSES


@LOSSES.register("dice")
class DiceLoss(nn.Module):
    def __init__(
        self,
        classes: list[int] | None = None,
        smooth: float = 1.0,
        batch_dice: bool = True,
        **_: object,
    ) -> None:
        super().__init__()
        self.classes = classes if classes is not None else [1, 2]
        self.smooth = smooth
        self.batch_dice = batch_dice

    def forward(self, logits, target, ignore=None, batch=None):
        num_classes = logits.shape[1]
        probs = logits.float().softmax(dim=1)  # (B, C, H, W)
        onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).to(probs.dtype)

        if ignore is not None:
            keep = (~ignore.bool()).unsqueeze(1).to(probs.dtype)  # (B, 1, H, W)
            probs = probs * keep
            onehot = onehot * keep

        p = probs[:, self.classes]
        y = onehot[:, self.classes]
        dims = (0, 2, 3) if self.batch_dice else (2, 3)
        intersection = (p * y).sum(dims)
        denominator = p.sum(dims) + y.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()
