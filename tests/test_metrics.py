"""Metrics on tiny hand-computed examples (M2)."""

import numpy as np
import pytest

from nucseg.metrics import aggregated_jaccard_index, dice_score, iou_score, panoptic_quality


def test_dice_iou_simple():
    gt = np.zeros((4, 4), bool)
    gt[:2] = True                     # 8 px
    pred = np.zeros((4, 4), bool)
    pred[:, :2] = True                # 8 px, overlap 4
    assert dice_score(pred, gt) == pytest.approx(0.5)
    assert iou_score(pred, gt) == pytest.approx(4 / 12)


def test_empty_conventions():
    z = np.zeros((4, 4), bool)
    o = np.ones((4, 4), bool)
    assert dice_score(z, z) == 1.0 and iou_score(z, z) == 1.0
    assert dice_score(z, o) == 0.0


def test_instance_metrics_perfect(two_touching_nuclei):
    assert aggregated_jaccard_index(two_touching_nuclei, two_touching_nuclei) == pytest.approx(1.0)
    pq = panoptic_quality(two_touching_nuclei, two_touching_nuclei)
    assert pq["pq"] == pytest.approx(1.0) and pq["fp"] == 0 and pq["fn"] == 0


def test_merged_nuclei_are_penalised(two_touching_nuclei):
    merged = two_touching_nuclei.copy()
    merged[merged == 2] = 1
    assert aggregated_jaccard_index(merged, two_touching_nuclei) < 0.9
    pq = panoptic_quality(merged, two_touching_nuclei)
    assert pq["fn"] >= 1 and pq["pq"] < 1.0


def test_empty_prediction(two_touching_nuclei):
    empty = np.zeros_like(two_touching_nuclei)
    assert aggregated_jaccard_index(empty, two_touching_nuclei) == pytest.approx(0.0)
    assert panoptic_quality(empty, two_touching_nuclei)["pq"] == pytest.approx(0.0)
