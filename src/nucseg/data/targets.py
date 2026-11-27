"""Training targets derived from instance masks.

OWNER: M1
STATUS: TODO (``sem3_to_binary`` implemented)

The network predicts 3 classes per pixel (plan Mục 2):
    0 = background, 1 = nucleus interior, 2 = nucleus boundary
Binary mask (nucleus vs background) = class 1 OR 2.
The boundary class is what lets watershed (M4) split touching nuclei.
"""

from __future__ import annotations

import numpy as np

from nucseg.utils.notimpl import todo

BACKGROUND, INTERIOR, BOUNDARY = 0, 1, 2
CLASS_NAMES = ("background", "interior", "boundary")


def instance_to_sem3(inst: np.ndarray, boundary_width: int = 2) -> np.ndarray:
    """Convert a uint16 instance map into the uint8 3-class map.

    Every pixel of nucleus i that lies within ``boundary_width`` px of a pixel
    NOT belonging to i (background OR another nucleus) becomes BOUNDARY, the
    rest of the nucleus becomes INTERIOR.

    TODO(M1): e.g. ``skimage.segmentation.find_boundaries(inst, mode="inner")``
    + dilation restricted to the nucleus, or per-instance erosion.
    Must satisfy tests/test_targets.py (touching nuclei get a boundary between them).
    """
    raise todo("M1", "instance_to_sem3")


def sem3_to_binary(sem3: np.ndarray) -> np.ndarray:
    """3-class map (labels or argmax) -> uint8 {0,1} nucleus mask."""
    return (np.asarray(sem3) > BACKGROUND).astype(np.uint8)


def distance_map(inst: np.ndarray) -> np.ndarray:
    """OPTIONAL: per-nucleus normalised distance transform (alternative watershed marker).

    TODO(M4, optional): scipy.ndimage.distance_transform_edt per instance, scaled to [0, 1].
    """
    raise todo("M4", "distance_map")
