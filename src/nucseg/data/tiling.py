"""Overlapping-tile inference with weighted blending (plan Mục 4.2, Rủi ro 4).

OWNER: M3 (moved from M1, 4-week plan)
STATUS: TODO

A 1000x1000 image is covered by ``tile_size`` tiles with ``overlap`` px overlap.
Each tile's softmax output is multiplied by a weight map (higher in the centre,
low near edges) and accumulated; the sum is divided by the accumulated weights.

Required property (tests/test_tiling.py, "identity model" check from Rủi ro 4):
    sliding_window_predict(lambda x: x, image) == image   (up to float error)
for any image size, including sizes that are not a multiple of the stride.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import islice, product

import numpy as np

from nucseg.utils.notimpl import todo


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Start offsets covering [0, length) with tiles of size ``tile``.

    The last tile is aligned to the end (start = length - tile) so nothing is
    left uncovered; if length < tile return [0] (caller pads).

    TODO(M3). Example: tile_starts(1000, 256, 64) -> [0, 192, 384, 576, 744]
    """
    if length <= 0 or tile <= 0:
        raise ValueError("length and tile must be positive")
    if not 0 <= overlap < tile:
        raise ValueError("overlap must satisfy 0 <= overlap < tile")

    last = max(0, length - tile)
    return [*range(0, last, tile - overlap), last]

    raise todo("M3", "tile_starts")


def blend_weights(tile: int, mode: str = "gaussian", sigma_scale: float = 0.125) -> np.ndarray:
    """(tile, tile) float32 weight map, strictly > 0 everywhere.

    mode="gaussian": centred Gaussian with sigma = tile * sigma_scale (as in nnU-Net)
    mode="uniform" : all ones (plain averaging)

    TODO(M3)
    """
    if tile <= 0:
        raise ValueError("tile must be positive")
    if mode == "uniform":
        return np.ones((tile, tile), dtype=np.float32)
    if mode != "gaussian":
        raise ValueError("mode must be 'gaussian' or 'uniform'")
    if not np.isfinite(sigma_scale) or sigma_scale <= 0:
        raise ValueError("sigma_scale must be finite and positive")

    offsets = np.arange(tile) - (tile - 1) / 2
    profile = np.exp(-0.5 * (offsets / (tile * sigma_scale)) ** 2)
    # Keep even the outermost pixels covered for narrow Gaussians.
    return np.maximum(np.outer(profile, profile), 1e-8).astype(np.float32)

    raise todo("M3", "blend_weights")


def sliding_window_predict(predict_fn: Callable, image, tile: int = 256, overlap: int = 64,
                           blend: str = "gaussian", batch_size: int = 8):
    """Run ``predict_fn`` over overlapping tiles and stitch the outputs.

    Args:
        predict_fn: maps a (B, C_in, tile, tile) torch tensor to (B, C_out, tile, tile)
                    (already softmaxed probabilities when used for segmentation)
        image: (C_in, H, W) torch tensor
    Returns:
        (C_out, H, W) tensor of blended predictions

    TODO(M3): pad if H or W < tile, batch the tiles, accumulate
    ``out * w`` and ``w``, divide, crop padding away.
    """
    import torch
    from torch.nn.functional import pad

    if image.ndim != 3 or batch_size <= 0:
        raise ValueError("expected a (C, H, W) image and a positive batch_size")
    _, height, width = image.shape
    rows = tile_starts(height, tile, overlap)
    cols = tile_starts(width, tile, overlap)
    positions = product(rows, cols)
    weights = blend_weights(tile, blend)

    with torch.no_grad():
        if height < tile or width < tile:
            image = pad(image, (0, max(0, tile - width), 0, max(0, tile - height)))

        output = None
        while batch := list(islice(positions, batch_size)):
            patches = torch.stack([image[:, y:y + tile, x:x + tile] for y, x in batch])
            predictions = predict_fn(patches)
            if (predictions.ndim != 4 or predictions.shape[0] != len(batch)
                    or predictions.shape[-2:] != (tile, tile)):
                raise ValueError("predict_fn must return (B, C_out, tile, tile)")

            if output is None:
                # Match the predictor's device and accumulate in at least float32.
                dtype = torch.promote_types(predictions.dtype, torch.float32)
                weight = torch.as_tensor(weights, device=predictions.device, dtype=dtype)
                totals = weight.new_zeros(image.shape[-2:])
                output = weight.new_zeros((predictions.shape[1], *totals.shape))

            for index, (y, x) in enumerate(batch):
                output[:, y:y + tile, x:x + tile] += predictions[index] * weight
                totals[y:y + tile, x:x + tile] += weight

        return output[:, :height, :width] / totals[:height, :width]

    raise todo("M3", "sliding_window_predict")
