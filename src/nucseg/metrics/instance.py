"""Object-level metrics on instance maps (0 = background, 1..N = objects). OWNER: M4.

AJI — Kumar et al., IEEE TMI 2017 (the MoNuSeg paper):
  for each GT object G_i pick the predicted object S_j maximising IoU(G_i, S_j);
  AJI = sum_i |G_i ∩ S_j*| / ( sum_i |G_i ∪ S_j*| + sum_{unused S_k} |S_k| )

PQ — Kirillov et al., CVPR 2019 (as used in HoVer-Net / PanNuke):
  match pairs with IoU > 0.5 (unique), TP/FP/FN
  DQ = TP / (TP + 0.5 FP + 0.5 FN),  SQ = mean IoU of TP pairs,  PQ = DQ * SQ
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import relabel_sequential


def _pairwise_stats(
    pred_inst: np.ndarray,
    gt_inst: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Relabel masks sequentially and compute pairwise intersection, union, and IoU."""
    if pred_inst.shape != gt_inst.shape:
        raise ValueError(f"Shape mismatch: pred_inst {pred_inst.shape} != gt_inst {gt_inst.shape}")

    gt = relabel_sequential(np.asarray(gt_inst, dtype=np.int64))[0]
    pred = relabel_sequential(np.asarray(pred_inst, dtype=np.int64))[0]
    n_gt = int(gt.max())
    n_pred = int(pred.max())

    if n_gt == 0 or n_pred == 0:
        gt_areas = np.bincount(gt.ravel())[1:] if n_gt > 0 else np.zeros(0, dtype=np.int64)
        pred_areas = np.bincount(pred.ravel())[1:] if n_pred > 0 else np.zeros(0, dtype=np.int64)
        empty = np.zeros((n_gt, n_pred), dtype=np.int64)
        return gt_areas, pred_areas, empty, empty, empty.astype(np.float64)

    stride = n_pred + 1
    flat_idx = gt.ravel() * stride + pred.ravel()
    counts = np.bincount(flat_idx, minlength=(n_gt + 1) * stride).reshape(n_gt + 1, n_pred + 1)

    gt_areas = counts.sum(axis=1)[1:]
    pred_areas = counts.sum(axis=0)[1:]
    inter = counts[1:, 1:]
    union = gt_areas[:, None] + pred_areas[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)
    return gt_areas, pred_areas, inter, union, iou


def aggregated_jaccard_index(pred_inst: np.ndarray, gt_inst: np.ndarray) -> float:
    """Compute Aggregated Jaccard Index (Kumar et al., IEEE TMI 2017)."""
    gt_areas, pred_areas, inter, union, iou = _pairwise_stats(pred_inst, gt_inst)
    n_gt, n_pred = len(gt_areas), len(pred_areas)

    if n_gt == 0 and n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0

    best_pred = np.argmax(iou, axis=1)
    best_inter = inter[np.arange(n_gt), best_pred]
    best_union = union[np.arange(n_gt), best_pred]

    # Only count a match when there is actual overlap; otherwise add |G_i| to union
    matched = best_inter > 0
    overall_inter = int(best_inter[matched].sum())
    overall_union = int(best_union[matched].sum() + gt_areas[~matched].sum())

    used_pred = np.zeros(n_pred, dtype=bool)
    used_pred[best_pred[matched]] = True
    overall_union += int(pred_areas[~used_pred].sum())

    return float(overall_inter / overall_union) if overall_union > 0 else 0.0


def panoptic_quality(
    pred_inst: np.ndarray,
    gt_inst: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Panoptic Quality (Kirillov et al., CVPR 2019).

    Returns {"pq", "dq", "sq", "tp", "fp", "fn"}.
    """
    gt_areas, pred_areas, _, _, iou = _pairwise_stats(pred_inst, gt_inst)
    n_gt, n_pred = len(gt_areas), len(pred_areas)

    if n_gt == 0 and n_pred == 0:
        return {"pq": 1.0, "dq": 1.0, "sq": 1.0, "tp": 0.0, "fp": 0.0, "fn": 0.0}
    if n_gt == 0 or n_pred == 0:
        return {
            "pq": 0.0,
            "dq": 0.0,
            "sq": 0.0,
            "tp": 0.0,
            "fp": float(n_pred),
            "fn": float(n_gt),
        }

    if iou_threshold >= 0.5:
        # Strict IoU > 0.5 mathematically guarantees unique 1-to-1 matches
        matched_ious = iou[iou > iou_threshold]
    else:
        row_ind, col_ind = linear_sum_assignment(-iou)
        pair_ious = iou[row_ind, col_ind]
        matched_ious = pair_ious[pair_ious > iou_threshold]

    tp = int(matched_ious.size)
    fp = n_pred - tp
    fn = n_gt - tp

    dq = tp / (tp + 0.5 * fp + 0.5 * fn)
    sq = float(matched_ious.mean()) if tp > 0 else 0.0
    pq = dq * sq

    return {
        "pq": float(pq),
        "dq": float(dq),
        "sq": float(sq),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }
