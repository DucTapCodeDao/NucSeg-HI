"""Pixel-level metrics on binary masks. OWNER: M2. STATUS: TODO

Convention for empty masks (decide + keep it!): if pred and gt are both empty
return 1.0; if exactly one is empty return 0.0. tests/test_metrics.py encodes this.
Per-image scores are averaged over images (macro), NOT computed on the
concatenation of all pixels — state this in the report.
"""

from __future__ import annotations

import numpy as np

from nucseg.utils.notimpl import todo


def dice_score(pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray | None = None) -> float:
    """2|P∩G| / (|P| + |G|) for bool/{0,1} arrays of the same shape. TODO(M2)."""
    raise todo("M2", "dice_score")


def iou_score(pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray | None = None) -> float:
    """|P∩G| / |P∪G|. TODO(M2)."""
    raise todo("M2", "iou_score")
