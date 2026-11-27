"""Data quality-control statistics -> docs/data_qc_report.md (deliverable #2, plan Mục 8).

OWNER: M1 (M3 runs it for NuInsSeg)
STATUS: TODO
"""

from __future__ import annotations

from pathlib import Path

from nucseg.utils.notimpl import todo


def image_stats(image_id: str, inst, sem3, ignore=None) -> dict:
    """Per-image numbers: n_nuclei, fg_ratio (nucleus pixels / all pixels),
    boundary_ratio, mean/median nucleus area (px), n_tiny (< 30 px), n_touching
    (instances sharing a border), ignored_ratio.

    TODO(M1)
    """
    raise todo("M1", "image_stats")


def dataset_report(root: str | Path, dataset: str, out_csv: str | Path, out_md: str | Path) -> None:
    """Compute ``image_stats`` for every image, aggregate per subset and per organ,
    and write a CSV + a Markdown summary (tables only; figures go to results/figures/).

    Must report (plan Mục 8.2): number of images, number of nuclei, foreground
    ratio (train vs test — compare with 21.6 % for MoNuSeg test), detected problems
    (empty masks, misaligned polygons, overlaps, unknown organ).

    TODO(M1)
    """
    raise todo("M1", "dataset_report")
