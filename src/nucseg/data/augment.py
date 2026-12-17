"""Data augmentation pipeline (plan Mục 4.2).

OWNER: M5
STATUS: DONE (M5-05)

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
      hed_jitter: 0.01      # stain jitter in HED space (Tellez et al. 2019)
      hsv_jitter: [0.05, 0.1, 0.1]   # hue, saturation, value

What each key does (order of application):
  1. geometry, same for image / mask / ignore, output size == input size
     * flip     : horizontal flip p=0.5, vertical flip p=0.5
     * rot90    : k * 90 degrees, k uniform in {0,1,2,3} ({0,2} if not square)
     * scale    : p=0.5, factor ~ U(lo, hi); image bilinear, mask/ignore nearest;
                  then random crop (zoom in) or reflect padding (zoom out) back
                  to the input size
  2. colour, image only
     * hed_jitter: sigma for ``hed_jitter`` (always applied when > 0)
     * hsv_jitter: hue shift ~ U(-h, h) of a full turn, saturation and value
                   multiplied by 1 + U(-s, s), 1 + U(-v, v) (always when > 0)
     * blur_p   : Gaussian blur, sigma ~ U(0.5, 1.5)
     * noise_p  : additive Gaussian noise, std ~ U(0.01, 0.03) * 255
  Labels are never interpolated, so mask values stay in {0, 1, 2}; dtypes of
  the inputs are preserved (ignore may be bool or uint8).

Randomness: ``seed`` seeds a numpy Generator. Inside DataLoader workers the
generator is re-seeded from (seed, worker seed) so that workers do NOT repeat
the same augmentations (torch reseeds ``random``/torch per worker, but not a
numpy Generator copied into the worker). The transform is a picklable object,
so it also works with Windows "spawn" workers.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from skimage.color import hed_from_rgb, rgb_from_hed

Transform = Callable[
    [np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
]


# Colour deconvolution exactly as skimage.color.rgb2hed / hed2rgb (Ruifrok & Johnston 2001),
# re-implemented in float32 with a lookup table for the log: ~4x faster per 256x256 crop.
_LOG_ADJUST = np.float32(np.log(1e-6))
_OD_LUT = (np.log(np.maximum(np.arange(256) / 255.0, 1e-6)) / np.log(1e-6)).astype(np.float32)
_HED_FROM_RGB = hed_from_rgb.astype(np.float32)
_RGB_FROM_HED = rgb_from_hed.astype(np.float32)


def rgb_to_hed(image: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> float32 HED, identical to ``skimage.color.rgb2hed``."""
    return np.maximum(_OD_LUT[image] @ _HED_FROM_RGB, 0.0)


def hed_to_rgb(hed: np.ndarray) -> np.ndarray:
    """float HED -> float32 RGB in [0, 1], identical to ``skimage.color.hed2rgb``."""
    return np.clip(np.exp((hed * _LOG_ADJUST) @ _RGB_FROM_HED), 0.0, 1.0)


def identity(image: np.ndarray, mask: np.ndarray, ignore: np.ndarray):
    return image, mask, ignore


def hed_jitter(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Perturb H, E, D channels: x' = x * (1 + a) + b, a,b ~ U(-sigma, sigma).

    One (a, b) pair per channel, drawn once per image (Tellez et al., MedIA 2019).
    Input and output: (H, W, 3) uint8 RGB.
    """
    if sigma <= 0:
        return image
    hed = rgb_to_hed(image)  # skimage units: optical density / -log(1e-6), roughly [0, 0.2]
    alpha = rng.uniform(-sigma, sigma, size=3).astype(np.float32)
    beta = rng.uniform(-sigma, sigma, size=3).astype(np.float32)
    hed = hed * (1.0 + alpha) + beta
    rgb = hed_to_rgb(hed)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def _nearest_resize(label: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbour resize for label maps of any dtype (pixel-centre aligned like cv2)."""
    h, w = label.shape[:2]
    rows = np.clip(np.floor((np.arange(out_h) + 0.5) * h / out_h).astype(int), 0, h - 1)
    cols = np.clip(np.floor((np.arange(out_w) + 0.5) * w / out_w).astype(int), 0, w - 1)
    return label[rows[:, None], cols[None, :]]


def _fit(arr: np.ndarray, h: int, w: int, top: int, left: int) -> np.ndarray:
    """Crop (if larger) or reflect-pad (if smaller) ``arr`` back to (h, w)."""
    ah, aw = arr.shape[:2]
    if ah >= h and aw >= w:
        return arr[top : top + h, left : left + w]
    pad_h, pad_w = h - ah, w - aw
    pad = [(pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)]
    pad += [(0, 0)] * (arr.ndim - 2)
    return np.pad(arr, pad, mode="reflect")


class Augmentation:
    """Callable (image_u8, mask, ignore) -> (image_u8, mask, ignore) built from a config dict."""

    def __init__(self, cfg: dict, seed: int | None = None) -> None:
        self.flip = bool(cfg.get("flip", False))
        self.rot90 = bool(cfg.get("rot90", False))
        scale = cfg.get("scale")
        self.scale = (float(scale[0]), float(scale[1])) if scale else None
        self.blur_p = float(cfg.get("blur_p", 0.0))
        self.noise_p = float(cfg.get("noise_p", 0.0))
        self.hed_sigma = float(cfg.get("hed_jitter", 0.0))
        hsv = cfg.get("hsv_jitter") or (0.0, 0.0, 0.0)
        self.hsv = tuple(float(x) for x in hsv)
        self.seed = seed
        self._rng: np.random.Generator | None = None
        self._worker_seed: int | None = None

    # ------------------------------------------------------------------ randomness
    def _get_rng(self) -> np.random.Generator:
        worker_seed = None
        try:
            from torch.utils.data import get_worker_info

            info = get_worker_info()
            worker_seed = None if info is None else int(info.seed)
        except ImportError:  # torch is optional for this module
            pass
        if self._rng is None or worker_seed != self._worker_seed:
            if worker_seed is None:
                entropy = self.seed
            else:
                entropy = [0 if self.seed is None else self.seed, worker_seed]
            self._rng = np.random.default_rng(entropy)
            self._worker_seed = worker_seed
        return self._rng

    # ------------------------------------------------------------------ geometry
    def _geometric(self, rng, image, mask, ignore):
        if self.flip:
            if rng.random() < 0.5:
                image, mask, ignore = image[:, ::-1], mask[:, ::-1], ignore[:, ::-1]
            if rng.random() < 0.5:
                image, mask, ignore = image[::-1], mask[::-1], ignore[::-1]
        if self.rot90:
            square = image.shape[0] == image.shape[1]
            k = int(rng.integers(0, 4)) if square else 2 * int(rng.integers(0, 2))
            if k:
                image, mask, ignore = (np.rot90(a, k) for a in (image, mask, ignore))
        if self.scale is not None and rng.random() < 0.5:
            factor = rng.uniform(*self.scale)
            h, w = image.shape[:2]
            nh, nw = max(1, round(h * factor)), max(1, round(w * factor))
            if (nh, nw) != (h, w):
                top = int(rng.integers(0, nh - h + 1)) if nh > h else 0
                left = int(rng.integers(0, nw - w + 1)) if nw > w else 0
                image = cv2.resize(
                    np.ascontiguousarray(image), (nw, nh), interpolation=cv2.INTER_LINEAR
                )
                mask = _nearest_resize(mask, nh, nw)
                ignore = _nearest_resize(ignore, nh, nw)
                image, mask, ignore = (_fit(a, h, w, top, left) for a in (image, mask, ignore))
        return image, mask, ignore

    # ------------------------------------------------------------------ colour (image only)
    def _hsv_jitter(self, rng, image):
        dh, ds, dv = self.hsv
        if dh <= 0 and ds <= 0 and dv <= 0:
            return image
        hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2HSV)  # uint8, H in [0, 180)
        values = np.arange(256, dtype=np.float32)
        hue_shift = rng.uniform(-dh, dh) * 180.0
        sat_gain = 1.0 + rng.uniform(-ds, ds)
        val_gain = 1.0 + rng.uniform(-dv, dv)
        # per-channel lookup tables (256 entries) instead of float maths on every pixel
        lut_h = (np.rint(values + hue_shift) % 180).astype(np.uint8)
        lut_s = np.clip(np.rint(values * sat_gain), 0, 255).astype(np.uint8)
        lut_v = np.clip(np.rint(values * val_gain), 0, 255).astype(np.uint8)
        hsv[..., 0] = lut_h[hsv[..., 0]]
        hsv[..., 1] = lut_s[hsv[..., 1]]
        hsv[..., 2] = lut_v[hsv[..., 2]]
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    def _colour(self, rng, image):
        image = hed_jitter(np.ascontiguousarray(image), self.hed_sigma, rng)
        image = self._hsv_jitter(rng, image)
        if self.blur_p > 0 and rng.random() < self.blur_p:
            image = cv2.GaussianBlur(np.ascontiguousarray(image), (0, 0), rng.uniform(0.5, 1.5))
        if self.noise_p > 0 and rng.random() < self.noise_p:
            std = rng.uniform(0.01, 0.03) * 255.0
            noisy = image.astype(np.float32) + std * rng.standard_normal(
                image.shape, dtype=np.float32
            )
            image = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
        return image

    def __call__(self, image: np.ndarray, mask: np.ndarray, ignore: np.ndarray):
        rng = self._get_rng()
        image, mask, ignore = self._geometric(rng, image, mask, ignore)
        image = self._colour(rng, image)
        # contiguous copies: flips/rot90 return negative-stride views (torch.from_numpy rejects them)
        return (
            np.ascontiguousarray(image, dtype=np.uint8),
            np.ascontiguousarray(mask),
            np.ascontiguousarray(ignore),
        )


def build_augmentation(cfg: dict | None, seed: int | None = None) -> Transform:
    """Return a callable (image_u8, mask, ignore) -> (image_u8, mask, ignore).

    ``cfg`` is the ``augment`` section of the config; ``None`` or
    ``enabled: false`` returns ``identity``. See the module docstring for what
    each key does.
    """
    if not cfg or not cfg.get("enabled", True):
        return identity
    return Augmentation(cfg, seed=seed)
