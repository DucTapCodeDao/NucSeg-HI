"""PyTorch datasets.

OWNER: M1
STATUS: Implemented (M1-08, M1-09).

Batch contract (every Dataset returns a dict; the trainer relies on these keys):
    "image"  : float32 tensor (3, H, W), normalised (see ``normalize``)
    "mask"   : int64 tensor (H, W) with values {0, 1, 2}
    "ignore" : bool tensor (H, W), True = excluded from loss (all False if none)
    "id"     : str image id
    (FullImageDataset also returns "inst": int64 (H, W) instance map for AJI/PQ)
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nucseg.utils.io import processed_paths, read_label, read_rgb

# ImageNet statistics (needed if a pretrained encoder is used — Rủi ro 2).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(img_u8: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 -> float32 HxWx3 standardised with ImageNet mean/std."""
    return ((img_u8.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD


def denormalize(img: np.ndarray) -> np.ndarray:
    """Inverse of ``normalize`` -> uint8, for visualisation."""
    out = (img * IMAGENET_STD + IMAGENET_MEAN) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover - lets data-only scripts run without torch
    _TorchDataset = object  # type: ignore[assignment,misc]


def _apply_stain(stain_normalizer: Any, img_u8: np.ndarray) -> np.ndarray:
    if stain_normalizer is None:
        return img_u8
    if hasattr(stain_normalizer, "transform"):
        return stain_normalizer.transform(img_u8)
    return stain_normalizer(img_u8)


def _load_sample(
    root: Path, dataset: str, image_id: str, include_inst: bool = False
) -> tuple[np.ndarray, ...]:
    paths = processed_paths(root, dataset, image_id)
    img = read_rgb(paths["images"])
    mask = np.asarray(read_label(paths["sem3_masks"]))
    if mask.shape != img.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} != image shape {img.shape[:2]} for {image_id!r}")

    if paths["ignore_masks"].is_file():
        ignore = np.asarray(read_label(paths["ignore_masks"])) > 0
        if ignore.shape != img.shape[:2]:
            raise ValueError(
                f"Ignore mask shape {ignore.shape} != image shape {img.shape[:2]} for {image_id!r}"
            )
    else:
        ignore = np.zeros(img.shape[:2], dtype=bool)

    if not include_inst:
        return img, mask, ignore

    inst = np.asarray(read_label(paths["inst_masks"]))
    if inst.shape != img.shape[:2]:
        raise ValueError(
            f"Instance mask shape {inst.shape} != image shape {img.shape[:2]} for {image_id!r}"
        )
    return img, mask, ignore, inst


def _to_tensors(
    img_u8: np.ndarray,
    mask: np.ndarray,
    ignore: np.ndarray,
    image_id: str,
    inst: np.ndarray | None = None,
) -> dict[str, Any]:
    import torch

    img_chw = np.ascontiguousarray(normalize(img_u8).transpose(2, 0, 1))
    out: dict[str, Any] = {
        "image": torch.from_numpy(img_chw),
        "mask": torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64)),
        "ignore": torch.from_numpy(np.ascontiguousarray(ignore, dtype=np.bool_)),
        "id": image_id,
    }
    if inst is not None:
        out["inst"] = torch.from_numpy(np.ascontiguousarray(inst, dtype=np.int64))
    return out


class PatchDataset(_TorchDataset):
    """Random ``crop_size`` patches from whole images, for TRAINING.

    Args:
        root: data root (contains processed/<dataset>/)
        dataset: e.g. "monuseg"
        ids: image ids from nucseg.data.splits.load_split
        crop_size: 256 in all main experiments (fairness rule, Mục 4.1)
        samples_per_epoch: length of one "epoch" (training is step-based)
        transform: callable(image_u8, mask, ignore) -> (image_u8, mask, ignore)
                   built by nucseg.data.augment.build_augmentation
        stain_normalizer: optional fitted MacenkoNormalizer (applied BEFORE augmentation)
        cache: keep all images in RAM (30 x 1000x1000 MoNuSeg images ≈ 90 MB — fine)
    """

    def __init__(
        self,
        root: str | Path,
        dataset: str,
        ids: Sequence[str],
        crop_size: int = 256,
        samples_per_epoch: int = 1000,
        transform: Callable | None = None,
        stain_normalizer: Any = None,
        cache: bool = True,
    ) -> None:
        self.root = Path(root)
        self.dataset = dataset
        self.ids = list(ids)
        if not self.ids:
            raise ValueError("ids must not be empty")
        if crop_size <= 0:
            raise ValueError(f"crop_size must be > 0, got {crop_size}")
        if samples_per_epoch <= 0:
            raise ValueError(f"samples_per_epoch must be > 0, got {samples_per_epoch}")

        self.crop_size = int(crop_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.transform = transform
        self.stain_normalizer = stain_normalizer
        self.cache = cache
        self._cache: list[tuple[np.ndarray, ...]] = (
            [_load_sample(self.root, self.dataset, iid, include_inst=False) for iid in self.ids]
            if cache
            else []
        )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        del idx  # step-based training samples randomly across cached images
        img_idx = random.randrange(len(self.ids))
        image_id = self.ids[img_idx]
        if self.cache:
            img, mask, ignore = self._cache[img_idx]
        else:
            img, mask, ignore = _load_sample(self.root, self.dataset, image_id, include_inst=False)

        h, w = img.shape[:2]
        cs = self.crop_size
        if h < cs or w < cs:
            pad_h = max(0, cs - h)
            pad_w = max(0, cs - w)
            img_mode = "reflect" if (h > 1 and w > 1) else "edge"
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode=img_mode)
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            ignore = np.pad(ignore, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=True)

        top = random.randrange(0, img.shape[0] - cs + 1)
        left = random.randrange(0, img.shape[1] - cs + 1)
        img_c = img[top : top + cs, left : left + cs].copy()
        mask_c = mask[top : top + cs, left : left + cs].copy()
        ignore_c = ignore[top : top + cs, left : left + cs].copy()

        img_c = _apply_stain(self.stain_normalizer, img_c)
        if self.transform is not None:
            img_c, mask_c, ignore_c = self.transform(img_c, mask_c, ignore_c)

        return _to_tensors(img_c, mask_c, ignore_c, image_id)


class FullImageDataset(_TorchDataset):
    """Whole images for VALIDATION / TEST (metrics are computed on full 1000x1000
    images after tiling + stitching, never on patches — plan Mục 2).
    """

    def __init__(
        self,
        root: str | Path,
        dataset: str,
        ids: Sequence[str],
        stain_normalizer: Any = None,
    ) -> None:
        self.root = Path(root)
        self.dataset = dataset
        self.ids = list(ids)
        if not self.ids:
            raise ValueError("ids must not be empty")
        self.stain_normalizer = stain_normalizer

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        image_id = self.ids[idx]
        img, mask, ignore, inst = _load_sample(self.root, self.dataset, image_id, include_inst=True)
        img = _apply_stain(self.stain_normalizer, img)
        return _to_tensors(img, mask, ignore, image_id, inst=inst)
