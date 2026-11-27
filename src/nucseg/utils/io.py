"""Image / mask I/O in the project's common on-disk format.

STATUS: implemented (repo setup).

Processed dataset layout (every dataset is converted to this, see docs/data_card.md)::

    data/processed/<dataset>/
        images/<id>.png        RGB uint8, HxWx3
        inst_masks/<id>.png    uint16 instance labels, 0 = background, 1..N = nuclei
        sem3_masks/<id>.png    uint8 {0: background, 1: nucleus interior, 2: boundary}
        ignore_masks/<id>.png  uint8 {0, 1}, 1 = ignore in loss/metrics (optional)
        meta.csv               one row per image (id, organ, source, height, width, ...)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SUBDIRS = ("images", "inst_masks", "sem3_masks", "ignore_masks")


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB (drops alpha)."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def write_rgb(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path)


def read_label(path: str | Path) -> np.ndarray:
    """Read a label PNG keeping its bit depth (uint8 or uint16)."""
    arr = np.asarray(Image.open(path))
    return arr.astype(np.uint16) if arr.dtype.kind in "iu" and arr.max() > 255 else arr


def write_instance_mask(path: str | Path, inst: np.ndarray) -> None:
    """Save an instance map as 16-bit PNG (supports up to 65535 nuclei per image)."""
    inst = np.asarray(inst)
    if inst.max() > np.iinfo(np.uint16).max:
        raise ValueError("Too many instances for a 16-bit PNG")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(inst.astype(np.uint16)).save(path)


def write_label_u8(path: str | Path, mask: np.ndarray) -> None:
    """Save a small-valued label map (3-class mask, ignore mask) as 8-bit PNG."""
    mask = np.asarray(mask)
    if mask.max() > 255:
        raise ValueError("Use write_instance_mask for values > 255")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(path)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def processed_paths(root: str | Path, dataset: str, image_id: str) -> dict[str, Path]:
    """Return the expected file paths of one processed sample."""
    base = Path(root) / "processed" / dataset
    return {sub: base / sub / f"{image_id}.png" for sub in SUBDIRS}
