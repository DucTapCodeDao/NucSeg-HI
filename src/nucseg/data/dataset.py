"""PyTorch datasets.

OWNER: M1
STATUS: TODO (interfaces fixed — M2's trainer depends on them)

Batch contract (every Dataset returns a dict; the trainer relies on these keys):
    "image"  : float32 tensor (3, H, W), normalised (see ``normalize``)
    "mask"   : int64 tensor (H, W) with values {0, 1, 2}
    "ignore" : bool tensor (H, W), True = excluded from loss (all False if none)
    "id"     : str image id
    (FullImageDataset also returns "inst": int64 (H, W) instance map for AJI/PQ)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from nucseg.utils.notimpl import todo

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

    TODO(M1): load images/masks once (cache), random crop (pad if the image is
    smaller than crop_size), apply stain norm -> transform -> normalize -> tensors.
    """

    def __init__(self, root: str | Path, dataset: str, ids: Sequence[str], crop_size: int = 256,
                 samples_per_epoch: int = 1000, transform: Callable | None = None,
                 stain_normalizer=None, cache: bool = True) -> None:
        raise todo("M1", "PatchDataset")


class FullImageDataset(_TorchDataset):
    """Whole images for VALIDATION / TEST (metrics are computed on full 1000x1000
    images after tiling + stitching, never on patches — plan Mục 2).

    TODO(M1): same keys as PatchDataset + "inst"; no crop, no augmentation.
    """

    def __init__(self, root: str | Path, dataset: str, ids: Sequence[str],
                 stain_normalizer=None) -> None:
        raise todo("M1", "FullImageDataset")
