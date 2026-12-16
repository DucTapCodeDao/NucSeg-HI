"""Pixel-level metrics on binary masks. OWNER: M2. STATUS: implemented

Convention for empty masks (decide + keep it!): if pred and gt are both empty
return 1.0; if exactly one is empty return 0.0. tests/test_metrics.py encodes this.
Per-image scores are averaged over images (macro), NOT computed on the
concatenation of all pixels — state this in the report.
"""

from __future__ import annotations

import numpy as np


def _counts(pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray | None) -> tuple[int, int, int]:
    """Return (|P∩G|, |P|, |G|) over the pixels that are not ignored."""
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {pred.shape} != gt shape {gt.shape}")
    if ignore is not None:
        keep = ~np.asarray(ignore).astype(bool)
        if keep.shape != pred.shape:
            raise ValueError(f"ignore shape {keep.shape} != pred shape {pred.shape}")
        pred, gt = pred[keep], gt[keep]
    return int(np.logical_and(pred, gt).sum()), int(pred.sum()), int(gt.sum())


def dice_score(pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray | None = None) -> float:
    """2|P∩G| / (|P| + |G|) for bool/{0,1} arrays of the same shape.

    ``ignore`` (True = excluded) removes those pixels from both masks.
    Both empty -> 1.0; exactly one empty -> 0.0.
    """
    inter, n_pred, n_gt = _counts(pred, gt, ignore)
    if n_pred + n_gt == 0:
        return 1.0
    return 2.0 * inter / (n_pred + n_gt)


def iou_score(pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray | None = None) -> float:
    """|P∩G| / |P∪G|. Same ``ignore`` and empty-mask conventions as ``dice_score``."""
    inter, n_pred, n_gt = _counts(pred, gt, ignore)
    union = n_pred + n_gt - inter
    if union == 0:
        return 1.0
    return inter / union
