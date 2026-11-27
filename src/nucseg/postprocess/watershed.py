"""Split touching nuclei with marker-controlled watershed (plan Mục 1.6, 4.3 Bước 3).

OWNER: M4
STATUS: TODO (``binary_connected_components`` implemented as the no-watershed baseline)

Suggested algorithm (document the final choice + tuned parameters in the report):
  1. fg      = P(interior) + P(boundary) > fg_threshold
  2. markers = connected components of (P(interior) > marker_threshold) after a
               small erosion / opening, drop markers < min_marker_size px
  3. energy  = -P(interior)  (or distance transform of fg)
  4. inst    = skimage.segmentation.watershed(energy, markers, mask=fg)
  5. remove objects < min_size px, fill holes
Tune thresholds on the VALIDATION set only, then freeze them (configs/base.yaml ->
postprocess section) before the single test run.
Experiment (Bước 3): AJI/PQ with vs without watershed
(``binary_connected_components`` is the "without" baseline).
"""

from __future__ import annotations

import numpy as np

from nucseg.utils.notimpl import todo


def binary_connected_components(probs: np.ndarray, fg_threshold: float = 0.5,
                                min_size: int = 10) -> np.ndarray:
    """Baseline WITHOUT watershed: label connected components of the nucleus mask.

    probs: (3, H, W) softmax output (bg, interior, boundary).
    """
    from skimage.measure import label

    fg = (probs[1] + probs[2]) > fg_threshold
    inst = label(fg, connectivity=1)
    sizes = np.bincount(inst.ravel())
    small = sizes < min_size
    small[0] = False
    inst[small[inst]] = 0
    return label(inst > 0, connectivity=1).astype(np.int32)


def probs_to_instances(probs: np.ndarray, fg_threshold: float = 0.5,
                       marker_threshold: float = 0.5, min_marker_size: int = 10,
                       min_size: int = 10) -> np.ndarray:
    """(3, H, W) probabilities -> (H, W) int32 instance map via watershed. TODO(M4)."""
    raise todo("M4", "probs_to_instances")
