"""Fixed train/val/test splits (image level, BEFORE patch cropping).

OWNER: M1 (``make_monuseg_split``, ``make_nuinsseg_split``)
STATUS: ``load_split``, test-set guard, and ``make_monuseg_split`` implemented (M1-07); ``make_nuinsseg_split`` TODO(M3).

Split files are committed to git under data/splits/ so the whole team uses the
SAME split. Format::

    {
      "dataset": "monuseg", "seed": 42, "created_by": "M1", "created": "2026-..",
      "notes": "...",
      "train": ["TCGA-...", ...],   # 30 ids
      "val":   ["TCGA-...", ...],   #  7 ids, 1 per multi-image organ
      "test":  ["TCGA-...", ...],   # 14 official test ids
      "organs": {"TCGA-...": "breast", ...}
    }

TEST-SET RULE (plan Mục 3C): the MoNuSeg test set is evaluated ONCE at the end.
``load_split(..., subset="test")`` raises unless the environment variable
``NUCSEG_ALLOW_TEST=1`` is set — only scripts/run_test_once.py sets it.
"""

from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from datetime import date
from pathlib import Path

from nucseg.utils.io import read_json, write_json
from nucseg.utils.misc import REPO_ROOT
from nucseg.utils.notimpl import todo

SPLIT_DIR = REPO_ROOT / "data" / "splits"
ALLOW_TEST_ENV = "NUCSEG_ALLOW_TEST"


class TestSetLockedError(PermissionError):
    pass


def split_path(dataset: str, split_dir: str | Path = SPLIT_DIR) -> Path:
    return Path(split_dir) / f"{dataset}_split.json"


def load_split(dataset: str, subset: str, split_dir: str | Path = SPLIT_DIR) -> list[str]:
    """Return the image ids of ``subset`` ('train' | 'val' | 'test')."""
    if subset == "test" and dataset == "monuseg" and os.environ.get(ALLOW_TEST_ENV) != "1":
        raise TestSetLockedError(
            "MoNuSeg test set is locked (plan Mục 3C: run ONCE at the end). "
            "Use scripts/run_test_once.py for the final evaluation."
        )
    data = read_json(split_path(dataset, split_dir))
    if subset not in data:
        raise KeyError(f"Subset {subset!r} not in {split_path(dataset, split_dir)}")
    return list(data[subset])


def make_monuseg_split(
    meta_csv: str | Path,
    n_val: int = 7,
    seed: int = 42,
    out_dir: str | Path = SPLIT_DIR,
) -> Path:
    """Create ``monuseg_split.json``: stratified train/val from train images + official test.

    Default ``n_val=7`` uses the full 37-image MoNuSeg 2018 training release
    (30 train / 7 val, picking 1 validation image per multi-image organ while
    keeping singleton organs in train), plus the 14 official test images.
    """
    with open(meta_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    train_rows = [r for r in rows if r["subset"] == "train"]
    test_rows = [r for r in rows if r["subset"] == "test"]
    if not train_rows:
        raise ValueError(f"No train rows found in {meta_csv}")
    if not (0 < n_val < len(train_rows)):
        raise ValueError(f"n_val must be in (0, {len(train_rows)}), got {n_val}")

    organs = {row["id"]: row["organ"] for row in sorted(rows, key=lambda r: r["id"])}
    test_ids = sorted(row["id"] for row in test_rows)
    all_train_ids = {row["id"] for row in train_rows}

    by_organ: dict[str, list[str]] = defaultdict(list)
    for row in train_rows:
        by_organ[row["organ"]].append(row["id"])

    rng = random.Random(seed)
    for organ in sorted(by_organ):
        by_organ[organ].sort()
        rng.shuffle(by_organ[organ])

    val_ids: list[str] = []

    # Pass 1: take 1 image from each multi-image organ (leaving >= 1 in train).
    multi_organs = sorted(
        (org for org, ids in by_organ.items() if len(ids) >= 2),
        key=lambda org: (-len(by_organ[org]), org),
    )
    for org in multi_organs:
        if len(val_ids) == n_val:
            break
        val_ids.append(by_organ[org].pop())

    # Pass 2: general round-robin fallback if n_val exceeds the number of multi-image organs.
    while len(val_ids) < n_val:
        candidates = sorted(
            (org for org, ids in by_organ.items() if len(ids) >= 2),
            key=lambda org: (-len(by_organ[org]), org),
        )
        if not candidates:
            candidates = sorted(org for org, ids in by_organ.items() if ids)
        if not candidates:
            break
        for org in candidates:
            if len(val_ids) == n_val:
                break
            val_ids.append(by_organ[org].pop())

    val_set = set(val_ids)
    train_ids = sorted(all_train_ids - val_set)
    val_ids = sorted(val_ids)
    test_set = set(test_ids)

    assert len(val_ids) == n_val
    assert not (set(train_ids) & val_set)
    assert not (set(train_ids) & test_set)
    assert not (val_set & test_set)

    payload = {
        "dataset": "monuseg",
        "seed": seed,
        "created_by": "M1",
        "created": date.today().isoformat(),
        "notes": (
            "Full MoNuSeg 2018 training release (37 images = 30 original Kumar 2017 + 7 added): "
            "stratified 30 train / 7 val (1 per multi-image organ), 14 official test."
        ),
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "organs": organs,
    }
    out_path = split_path("monuseg", out_dir)
    write_json(out_path, payload)
    return out_path


def make_nuinsseg_split(
    meta_csv: str | Path, seed: int = 42, out_dir: str | Path = SPLIT_DIR
) -> Path:
    """Split NuInsSeg for pretraining (train/val) — and as fallback main dataset (Rủi ro 1):
    train/val/test by whole image, test organs held out.

    TODO(M3)
    """
    raise todo("M3", "make_nuinsseg_split")
