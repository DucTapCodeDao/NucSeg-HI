"""Evaluation metrics. OWNER: M2.

Rules (plan Mục 2):
  * computed on FULL images (1000x1000 for MoNuSeg) after tiling + stitching
  * pixel level (mandatory): Dice, IoU of the binary nucleus mask
  * object level (if instance results are reported): AJI, PQ (+ DQ, SQ)
  * report mean ± std over 3 seeds (nucseg/engine/aggregate.py)
"""

from .instance import aggregated_jaccard_index, panoptic_quality
from .pixel import dice_score, iou_score

__all__ = ["aggregated_jaccard_index", "dice_score", "iou_score", "panoptic_quality"]
