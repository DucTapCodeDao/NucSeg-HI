"""Boundary loss (Kervadec et al., "Boundary loss for highly unbalanced
segmentation", MIDL 2019 / MedIA 2021). OWNER: M5. STATUS: TODO

  L_B = mean( phi_G(x) * s_theta(x) )
  phi_G: signed distance map of the ground-truth foreground (negative inside,
         positive outside), s_theta: predicted foreground probability.

Practical notes:
  * computing distance maps with scipy per batch is slow -> precompute in the
    Dataset (batch["dist_map"]) or compute on the 256x256 crop on CPU workers
  * the paper ramps the boundary weight up over training (see combo.py ``schedule``)
  * never used alone — always combined with a region loss (CE + Dice)
"""

from __future__ import annotations

import numpy as np
from torch import nn

from nucseg.losses import LOSSES
from nucseg.utils.notimpl import todo


def signed_distance_map(fg: np.ndarray) -> np.ndarray:
    """(H, W) bool -> float32 signed distance (neg inside, pos outside, 0 if empty).

    TODO(M5): scipy.ndimage.distance_transform_edt on fg and ~fg.
    """
    raise todo("M5", "signed_distance_map")


@LOSSES.register("boundary")
class BoundaryLoss(nn.Module):
    def __init__(self, foreground_classes: list[int] | None = None, **_: object) -> None:
        super().__init__()
        self.foreground_classes = foreground_classes or [1, 2]

    def forward(self, logits, target, ignore=None, batch=None):
        raise todo("M5", "BoundaryLoss.forward")
