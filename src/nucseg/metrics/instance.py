"""Object-level metrics on instance maps (0 = background, 1..N = objects). OWNER: M4 (moved from M2, 4-week plan).

STATUS: TODO

AJI — Kumar et al., IEEE TMI 2017 (the MoNuSeg paper):
  for each GT object G_i pick the predicted object S_j maximising IoU(G_i, S_j);
  AJI = sum_i |G_i ∩ S_j*| / ( sum_i |G_i ∪ S_j*| + sum_{unused S_k} |S_k| )

PQ — Kirillov et al., CVPR 2019 (as used in HoVer-Net / PanNuke):
  match pairs with IoU > 0.5 (unique), TP/FP/FN
  DQ = TP / (TP + 0.5 FP + 0.5 FN),  SQ = mean IoU of TP pairs,  PQ = DQ * SQ

Tests (tests/test_metrics.py) use tiny hand-computed examples: perfect
prediction -> 1.0, one missed object, one merged object, empty prediction.
Cross-check your implementation once against the official HoVer-Net
``compute_stats`` code on 1-2 real images and mention it in the report.
"""

from __future__ import annotations

import numpy as np

from nucseg.utils.notimpl import todo


def aggregated_jaccard_index(pred_inst: np.ndarray, gt_inst: np.ndarray) -> float:
    """TODO(M4). Relabel inputs to consecutive ids first (skimage.segmentation.relabel_sequential)."""
    raise todo("M4", "aggregated_jaccard_index")


def panoptic_quality(pred_inst: np.ndarray, gt_inst: np.ndarray,
                     iou_threshold: float = 0.5) -> dict[str, float]:
    """Return {"pq": ..., "dq": ..., "sq": ..., "tp": ..., "fp": ..., "fn": ...}. TODO(M4)."""
    raise todo("M4", "panoptic_quality")
