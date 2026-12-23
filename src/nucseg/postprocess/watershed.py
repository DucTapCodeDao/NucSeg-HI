"""Split touching nuclei with marker-controlled watershed (plan Mục 1.6, 4.3 Bước 3).

OWNER: M4
STATUS: implemented

Algorithm:
  1. fg      = P(interior) + P(boundary) > fg_threshold
  2. markers = connected components of (P(interior) > marker_threshold) after a
               3x3 cross binary opening, dropping markers < min_marker_size px
  3. energy  = -P(interior)
  4. inst    = skimage.segmentation.watershed(energy, markers, mask=fg)
  5. fill internal holes per instance (without overwriting neighbors), drop
     objects < min_size px, and relabel IDs consecutively 1..N
Tune thresholds on the VALIDATION set only, then freeze them (configs/base.yaml ->
postprocess section) before the single test run.
Experiment (Bước 3): AJI/PQ with vs without watershed
(``binary_connected_components`` is the "without" baseline).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.segmentation import watershed

_CROSS_3X3 = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=bool,
)


def binary_connected_components(
    probs: np.ndarray,
    fg_threshold: float = 0.5,
    min_size: int = 10,
) -> np.ndarray:
    """Baseline WITHOUT watershed: label connected components of the nucleus mask.

    probs: (3, H, W) softmax output (bg, interior, boundary).
    """
    fg = (probs[1] + probs[2]) > fg_threshold
    inst = label(fg, connectivity=1)
    sizes = np.bincount(inst.ravel())
    small = sizes < min_size
    small[0] = False
    inst[small[inst]] = 0
    return label(inst > 0, connectivity=1).astype(np.int32)


def probs_to_instances(
    probs: np.ndarray,
    fg_threshold: float = 0.5,
    marker_threshold: float = 0.5,
    min_marker_size: int = 10,
    min_size: int = 10,
) -> np.ndarray:
    """(3, H, W) probabilities -> (H, W) int32 instance map via watershed."""
    probs_arr = np.asarray(probs, dtype=np.float32)
    if probs_arr.ndim != 3 or probs_arr.shape[0] != 3:
        raise ValueError(f"Expected probs of shape (3, H, W), got {probs_arr.shape}")

    p_interior = probs_arr[1]
    p_boundary = probs_arr[2]
    fg = (p_interior + p_boundary) > fg_threshold
    if not np.any(fg):
        return np.zeros(fg.shape, dtype=np.int32)

    seed_mask = ndi.binary_opening(p_interior > marker_threshold, structure=_CROSS_3X3)
    markers = label(seed_mask, connectivity=1)
    marker_sizes = np.bincount(markers.ravel())
    small_markers = marker_sizes < min_marker_size
    small_markers[0] = False
    markers[small_markers[markers]] = 0
    if not np.any(markers):
        return np.zeros(fg.shape, dtype=np.int32)
    markers = label(markers > 0, connectivity=1)

    inst = watershed(-p_interior, markers, mask=fg, connectivity=1).astype(np.int32)

    for inst_id, slc in enumerate(ndi.find_objects(inst), start=1):
        if slc is None:
            continue
        sub = inst[slc]
        filled = ndi.binary_fill_holes(sub == inst_id)
        holes = filled & (sub == 0)
        if np.any(holes):
            sub[holes] = inst_id

    sizes = np.bincount(inst.ravel())
    small = sizes < min_size
    small[0] = False
    inst[small[inst]] = 0

    unique_ids = np.unique(inst)
    unique_ids = unique_ids[unique_ids > 0]
    if unique_ids.size == 0:
        return np.zeros(fg.shape, dtype=np.int32)
    lut = np.zeros(int(inst.max()) + 1, dtype=np.int32)
    lut[unique_ids] = np.arange(1, unique_ids.size + 1, dtype=np.int32)
    return lut[inst]
