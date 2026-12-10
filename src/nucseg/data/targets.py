"""Training targets derived from instance masks.

OWNER: M1
STATUS: ``instance_to_sem3`` and ``sem3_to_binary`` implemented (M1-06); ``distance_map`` TODO(M4).

The network predicts 3 classes per pixel (plan Mục 2):
    0 = background, 1 = nucleus interior, 2 = nucleus boundary
Binary mask (nucleus vs background) = class 1 OR 2.
The boundary class is what lets watershed (M4) split touching nuclei.
"""

from __future__ import annotations

import numpy as np
from skimage.morphology import dilation, disk
from skimage.segmentation import find_boundaries

from nucseg.utils.notimpl import todo

BACKGROUND, INTERIOR, BOUNDARY = 0, 1, 2
CLASS_NAMES = ("background", "interior", "boundary")


def instance_to_sem3(inst: np.ndarray, boundary_width: int = 2) -> np.ndarray:
    """Convert a uint16 instance map into the uint8 3-class map.

    Every pixel of nucleus i that lies within ``boundary_width`` px of a pixel
    NOT belonging to i (background OR another nucleus) becomes BOUNDARY, the
    rest of the nucleus becomes INTERIOR.
    """
    if boundary_width < 0:
        raise ValueError(f"boundary_width must be >= 0, got {boundary_width}")

    inst_arr = np.asarray(inst)
    sem = np.zeros(inst_arr.shape, dtype=np.uint8)
    fg = inst_arr > 0
    if not np.any(fg):
        return sem

    sem[fg] = INTERIOR
    if boundary_width == 0:
        return sem

    boundary = find_boundaries(inst_arr, connectivity=1, mode="inner") & fg
    if boundary_width > 1:
        boundary = dilation(boundary, footprint=disk(boundary_width - 1)) & fg
    sem[boundary] = BOUNDARY
    return sem


def sem3_to_binary(sem3: np.ndarray) -> np.ndarray:
    """3-class map (labels or argmax) -> uint8 {0,1} nucleus mask."""
    return (np.asarray(sem3) > BACKGROUND).astype(np.uint8)


def distance_map(inst: np.ndarray) -> np.ndarray:
    """OPTIONAL: per-nucleus normalised distance transform (alternative watershed marker).

    TODO(M4, optional): scipy.ndimage.distance_transform_edt per instance, scaled to [0, 1].
    """
    raise todo("M4", "distance_map")
