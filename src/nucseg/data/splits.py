"""Fixed train/val/test splits (image level, BEFORE patch cropping).

OWNER: M1 (``make_monuseg_split``, ``make_nuinsseg_split``)
STATUS: ``load_split`` + test-set guard implemented; split creation TODO.

Split files are committed to git under data/splits/ so the whole team uses the
SAME split. Format::

    {
      "dataset": "monuseg", "seed": 42, "created_by": "M1", "created": "2026-..",
      "train": ["TCGA-...", ...],   # 24 ids
      "val":   ["TCGA-...", ...],   #  6 ids, cover as many organs as possible
      "test":  ["TCGA-...", ...],   # 14 official test ids
      "organs": {"TCGA-...": "breast", ...}
    }

TEST-SET RULE (plan Mục 3C): the MoNuSeg test set is evaluated ONCE at the end.
``load_split(..., subset="test")`` raises unless the environment variable
``NUCSEG_ALLOW_TEST=1`` is set — only scripts/run_test_once.py sets it.
"""

from __future__ import annotations

import os
from pathlib import Path

from nucseg.utils.io import read_json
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


def make_monuseg_split(meta_csv: str | Path, n_val: int = 6, seed: int = 42,
                       out_dir: str | Path = SPLIT_DIR) -> Path:
    """Create data/splits/monuseg_split.json: 24 train / 6 val from the 30 train images.

    TODO(M1):
      * read meta.csv (needs ``organ`` column), keep official test ids as "test"
      * choose val so that it covers as many of the 7 organs as possible
        (e.g. stratified: one image per organ for 6 organs), fixed ``seed``
      * NO image may appear in two subsets (tests/test_splits.py checks this)
      * write JSON in the format documented above; return the path
    """
    raise todo("M1", "make_monuseg_split")


def make_nuinsseg_split(meta_csv: str | Path, seed: int = 42,
                        out_dir: str | Path = SPLIT_DIR) -> Path:
    """Split NuInsSeg for pretraining (train/val) — and as fallback main dataset (Rủi ro 1):
    train/val/test by whole image, test organs held out.

    TODO(M3)
    """
    raise todo("M3", "make_nuinsseg_split")
