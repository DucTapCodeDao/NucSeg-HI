"""Post-processing (M4): watershed must split touching nuclei, CC baseline must not."""

import numpy as np

from nucseg.data.targets import instance_to_sem3
from nucseg.postprocess.watershed import binary_connected_components, probs_to_instances


def _probs_from(inst):
    sem = instance_to_sem3(inst, boundary_width=1)
    return np.stack([(sem == k).astype(np.float32) for k in range(3)])


def test_cc_baseline_merges_touching(two_touching_nuclei):
    fg = (two_touching_nuclei > 0).astype(np.float32)
    probs = np.stack([1 - fg, fg, np.zeros_like(fg)])
    assert binary_connected_components(probs).max() == 2   # 2 touching merged + 1 isolated


def test_watershed_splits_touching(two_touching_nuclei):
    inst = probs_to_instances(_probs_from(two_touching_nuclei))
    assert inst.shape == two_touching_nuclei.shape
    assert inst.max() == 3
