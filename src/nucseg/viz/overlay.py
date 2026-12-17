"""Coloured mask overlays (deliverable #4: good AND failure cases, plan Mục 8).

OWNER: M4
STATUS: implemented

Use the same colours in every figure of the report:
    interior = green, boundary = yellow, GT contour = blue, prediction contour = red
    error map: TP = white, FP = red, FN = blue
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage.segmentation import find_boundaries

COLORS = {
    "interior": (0, 200, 0),
    "boundary": (255, 220, 0),
    "gt": (0, 120, 255),
    "pred": (255, 40, 40),
    "fp": (255, 0, 0),
    "fn": (0, 0, 255),
    "tp": (255, 255, 255),
}


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a 2D/3D image (uint8 or float in [0, 1]/[0, 255]) to uint8 RGB."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W) or (H, W, 3/4) image, got {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.size > 0 and float(arr.max()) <= 1.0 else 1.0
        arr = np.clip(np.round(arr * scale), 0, 255).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8, copy=True)
    return arr


def overlay_mask(
    image: np.ndarray,
    sem3: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend a 3-class mask (0=bg, 1=interior, 2=boundary) onto an RGB image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    base = _to_uint8_rgb(image).astype(np.float32)
    mask_arr = np.asarray(sem3)
    if mask_arr.shape != base.shape[:2]:
        raise ValueError(f"Shape mismatch: image {base.shape[:2]} != sem3 {mask_arr.shape}")

    out = base.copy()
    for cls_id, color_key in ((1, "interior"), (2, "boundary")):
        region = mask_arr == cls_id
        if np.any(region):
            color = np.asarray(COLORS[color_key], dtype=np.float32)
            out[region] = (1.0 - alpha) * base[region] + alpha * color
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def overlay_contours(
    image: np.ndarray,
    gt_inst: np.ndarray,
    pred_inst: np.ndarray,
) -> np.ndarray:
    """Draw GT (blue) and predicted (red) instance contours onto an RGB image."""
    out = _to_uint8_rgb(image)
    gt = np.asarray(gt_inst)
    pred = np.asarray(pred_inst)
    if gt.shape != out.shape[:2] or pred.shape != out.shape[:2]:
        raise ValueError(f"Shape mismatch: image {out.shape[:2]}, gt {gt.shape}, pred {pred.shape}")

    gt_bounds = find_boundaries(gt, mode="inner")
    pred_bounds = find_boundaries(pred, mode="inner")
    out[gt_bounds] = COLORS["gt"]
    out[pred_bounds] = COLORS["pred"]
    return out


def error_map(pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    """Create an RGB TP (white) / FP (red) / FN (blue) error map."""
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} != gt {gt.shape}")

    out = np.zeros((*gt.shape, 3), dtype=np.uint8)
    out[pred & gt] = COLORS["tp"]
    out[pred & ~gt] = COLORS["fp"]
    out[~pred & gt] = COLORS["fn"]
    return out


def side_by_side(
    panels: list[np.ndarray],
    titles: list[str],
    out_path: str | Path,
) -> None:
    """Save a 1xN matplotlib figure (e.g. image | GT | prediction | error)."""
    if not panels:
        raise ValueError("panels must be non-empty")
    if len(panels) != len(titles):
        raise ValueError(f"panels ({len(panels)}) and titles ({len(titles)}) must match")

    n = len(panels)
    fig = Figure(figsize=(4 * n, 4), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, n, squeeze=False)[0]

    for ax, panel, title in zip(axes, panels, titles, strict=True):
        arr = np.asarray(panel)
        ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
