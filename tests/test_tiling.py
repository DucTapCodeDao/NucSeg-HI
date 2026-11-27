"""Tiling + blending (M1). Identity-model check from Rủi ro 4."""

import pytest

from nucseg.data.tiling import blend_weights, tile_starts


def test_tile_starts_cover_everything():
    starts = tile_starts(1000, 256, 64)
    assert starts[0] == 0 and starts[-1] == 1000 - 256
    assert all(b - a <= 256 - 64 for a, b in zip(starts, starts[1:]))


def test_tile_starts_small_image():
    assert tile_starts(200, 256, 64) == [0]


def test_blend_weights_positive():
    w = blend_weights(256)
    assert w.shape == (256, 256) and (w > 0).all()
    assert w[128, 128] >= w[0, 0]


@pytest.mark.parametrize("hw", [(1000, 1000), (512, 512), (300, 517), (200, 200)])
def test_identity_model_reconstructs_image(hw):
    torch = pytest.importorskip("torch")
    from nucseg.data.tiling import sliding_window_predict

    img = torch.rand(3, *hw)
    out = sliding_window_predict(lambda x: x, img, tile=256, overlap=64)
    assert out.shape == img.shape
    assert torch.allclose(out, img, atol=1e-5)
