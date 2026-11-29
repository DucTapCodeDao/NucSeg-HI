"""TNBC v1.1 -> common format (external test set, optional — plan Giai đoạn D).

OWNER: M4 (conversion + evaluation; moved from M1, 4-week plan).
STATUS: TODO

TNBC: 50 images 512x512 from 11 breast-cancer patients. Folders ``Slide_XX``
(images) and ``GT_XX`` (binary masks). Instance labels must be derived with
connected components (touching nuclei may merge — note this in the report).
TNBC is NEVER used for training or model selection.
"""

from __future__ import annotations

from pathlib import Path

from nucseg.utils.notimpl import todo


def convert_tnbc(raw_dir: str | Path = "data/raw/tnbc",
                 out_dir: str | Path = "data/processed/tnbc",
                 boundary_width: int = 2) -> None:
    """TODO(M4): read Slide_xx/GT_xx pairs, label connected components -> inst_masks,
    instance_to_sem3 -> sem3_masks, meta.csv with column ``patient``."""
    raise todo("M4", "convert_tnbc")
