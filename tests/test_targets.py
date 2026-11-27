"""3-class targets (M1)."""

import numpy as np

from nucseg.data.targets import BACKGROUND, BOUNDARY, INTERIOR, instance_to_sem3, sem3_to_binary


def test_sem3_to_binary():
    assert sem3_to_binary(np.array([[0, 1, 2]])).tolist() == [[0, 1, 1]]


def test_instance_to_sem3_values_and_coverage(two_touching_nuclei):
    sem = instance_to_sem3(two_touching_nuclei, boundary_width=1)
    assert sem.dtype == np.uint8 and sem.shape == two_touching_nuclei.shape
    assert set(np.unique(sem)) <= {BACKGROUND, INTERIOR, BOUNDARY}
    # nucleus pixels stay nucleus, background stays background
    assert np.array_equal(sem > 0, two_touching_nuclei > 0)


def test_touching_nuclei_are_separated_by_boundary(two_touching_nuclei):
    from skimage.measure import label

    sem = instance_to_sem3(two_touching_nuclei, boundary_width=1)
    n_interior = label(sem == INTERIOR, connectivity=1).max()
    assert n_interior == 3, "interiors of touching nuclei must not be connected"
