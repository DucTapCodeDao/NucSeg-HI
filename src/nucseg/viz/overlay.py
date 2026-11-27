"""Coloured mask overlays (deliverable #4: good AND failure cases, plan Mục 8).

OWNER: M4
STATUS: TODO

Use the same colours in every figure of the report:
    interior = green, boundary = yellow, GT contour = blue, prediction contour = red
    error map: TP = white, FP = red, FN = blue
"""

from __future__ import annotations

import numpy as np

from nucseg.utils.notimpl import todo

COLORS = {"interior": (0, 200, 0), "boundary": (255, 220, 0), "gt": (0, 120, 255),
          "pred": (255, 40, 40), "fp": (255, 0, 0), "fn": (0, 0, 255), "tp": (255, 255, 255)}


def overlay_mask(image: np.ndarray, sem3: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a 3-class mask onto an RGB image. TODO(M4)."""
    raise todo("M4", "overlay_mask")


def overlay_contours(image: np.ndarray, gt_inst: np.ndarray, pred_inst: np.ndarray) -> np.ndarray:
    """Draw GT and predicted instance contours (skimage.segmentation.find_boundaries). TODO(M4)."""
    raise todo("M4", "overlay_contours")


def error_map(pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    """RGB TP/FP/FN map. TODO(M4)."""
    raise todo("M4", "error_map")


def side_by_side(panels: list[np.ndarray], titles: list[str], out_path: str) -> None:
    """Save a 1xN matplotlib figure (image | GT | prediction | error). TODO(M4)."""
    raise todo("M4", "side_by_side")
