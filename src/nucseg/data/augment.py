"""Data augmentation pipeline (plan Mục 4.2).

OWNER: M5
STATUS: TODO

All augmentations operate on uint8 RGB + label maps BEFORE normalisation.
Geometric transforms must be applied identically to image, mask and ignore
(masks use nearest-neighbour interpolation — never bilinear on labels!).

Config (configs/augment/*.yaml)::

    augment:
      enabled: true
      flip: true            # horizontal + vertical
      rot90: true
      scale: [0.9, 1.1]     # mild rescale
      blur_p: 0.2
      noise_p: 0.2
      hed_jitter: 0.03      # stain jitter in HED space (Tellez et al. 2019)
      hsv_jitter: [0.05, 0.1, 0.1]   # hue, saturation, value
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from nucseg.utils.notimpl import todo

Transform = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def identity(image: np.ndarray, mask: np.ndarray, ignore: np.ndarray):
    return image, mask, ignore


def hed_jitter(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Perturb H, E, D channels: x' = x * (1 + a) + b, a,b ~ U(-sigma, sigma).

    TODO(M5): skimage.color.rgb2hed / hed2rgb; return uint8.
    """
    raise todo("M5", "hed_jitter")


def build_augmentation(cfg: dict | None, seed: int | None = None) -> Transform:
    """Return a callable (image_u8, mask, ignore) -> (image_u8, mask, ignore).

    ``cfg`` is the ``augment`` section of the config; ``None`` or
    ``enabled: false`` returns ``identity``.

    TODO(M5): albumentations (``additional_targets`` for ignore) or numpy;
    mask values must stay within {0, 1, 2} (tests/test_augment.py).
    """
    if not cfg or not cfg.get("enabled", True):
        return identity
    raise todo("M5", "build_augmentation")
