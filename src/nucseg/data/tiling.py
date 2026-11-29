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

import numpy as np

from nucseg.utils.notimpl import todo


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Start offsets covering [0, length) with tiles of size ``tile``.

    The last tile is aligned to the end (start = length - tile) so nothing is
    left uncovered; if length < tile return [0] (caller pads).

    TODO(M3). Example: tile_starts(1000, 256, 64) -> [0, 192, 384, 576, 744]
    """
    raise todo("M3", "tile_starts")


def blend_weights(tile: int, mode: str = "gaussian", sigma_scale: float = 0.125) -> np.ndarray:
    """(tile, tile) float32 weight map, strictly > 0 everywhere.

    mode="gaussian": centred Gaussian with sigma = tile * sigma_scale (as in nnU-Net)
    mode="uniform" : all ones (plain averaging)

    TODO(M3)
    """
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
    raise todo("M3", "sliding_window_predict")
