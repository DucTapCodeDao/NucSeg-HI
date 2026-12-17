"""Boundary loss (Kervadec et al., "Boundary loss for highly unbalanced
segmentation", MIDL 2019 / MedIA 2021). OWNER: M5. STATUS: DONE (M5-03)

  L_B = mean( phi_G(x) * s_theta(x) )
  phi_G: signed distance map of the ground-truth foreground (negative inside,
         positive outside), s_theta: predicted foreground probability.

Implementation choices:
  * foreground = nucleus interior + boundary (classes 1 and 2), s = P(1) + P(2)
  * phi is in PIXELS (as in the paper, no normalisation); its scale grows with
    the distance to the nearest nucleus, so the term is ramped up slowly via the
    ``schedule`` of ComboLoss (configs/loss/ce_dice_boundary.yaml)
  * phi is taken from ``batch["dist_map"]`` (B, H, W) if the Dataset provides it,
    otherwise computed here on CPU with scipy per image (~10 ms per 256x256 crop,
    ~85 ms per batch of 8 on a laptop CPU; moving it into the Dataset workers
    would hide this cost)
  * ignored pixels contribute nothing; the mean is over non-ignored pixels
  * the value can be negative (perfect prediction -> mean of phi inside nuclei)
  * never used alone — always combined with a region loss (CE + Dice)
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from nucseg.losses import LOSSES


def signed_distance_map(fg: np.ndarray) -> np.ndarray:
    """(H, W) bool -> float32 signed distance (neg inside, pos outside, 0 if empty).

    Outside the foreground: Euclidean distance to the nearest foreground pixel (> 0).
    Inside the foreground: minus the distance to the nearest background pixel (< 0).
    A mask with no foreground (or no background) has no boundary -> all zeros.
    """
    fg = np.asarray(fg, dtype=bool)
    if not fg.any() or fg.all():
        return np.zeros(fg.shape, dtype=np.float32)
    outside = distance_transform_edt(~fg)  # 0 on foreground pixels
    inside = distance_transform_edt(fg)  # 0 on background pixels
    return (outside - inside).astype(np.float32)


@LOSSES.register("boundary")
class BoundaryLoss(nn.Module):
    def __init__(self, foreground_classes: list[int] | None = None, **_: object) -> None:
        super().__init__()
        self.foreground_classes = foreground_classes or [1, 2]

    def _distance_maps(self, target: torch.Tensor) -> torch.Tensor:
        classes = torch.as_tensor(self.foreground_classes, device=target.device)
        fg = torch.isin(target, classes).cpu().numpy()  # (B, H, W) bool
        phi = np.stack([signed_distance_map(m) for m in fg])
        return torch.from_numpy(phi).to(target.device)

    def forward(self, logits, target, ignore=None, batch=None):
        probs = logits.float().softmax(dim=1)
        s = probs[:, self.foreground_classes].sum(dim=1)  # (B, H, W) foreground probability

        if isinstance(batch, dict) and batch.get("dist_map") is not None:
            phi = batch["dist_map"].to(device=s.device, dtype=s.dtype)
        else:
            phi = self._distance_maps(target).to(s.dtype)

        keep = torch.ones_like(s)
        if ignore is not None:
            keep = (~ignore.bool()).to(s.dtype)
        return (phi * s * keep).sum() / keep.sum().clamp_min(1.0)
