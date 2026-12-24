"""Macenko stain normalisation (M5), on synthetic two-stain images."""

import numpy as np
import pytest

from nucseg.data.stain import MacenkoNormalizer, build_stain_normalizer

# Realistic H&E stain vectors (columns H, E): eosin absorbs mostly green, some blue and red.
HE_A = np.array([[0.56, 0.22], [0.72, 0.80], [0.41, 0.56]])
HE_B = np.array([[0.65, 0.28], [0.70, 0.88], [0.29, 0.38]])


def _slide(stains: np.ndarray, strength: float = 1.0, seed: int = 0) -> np.ndarray:
    """96x96 image: eosin background, haematoxylin squares, a white border."""
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.0, 0.1, (96, 96))
    e = rng.uniform(0.8, 1.2, (96, 96))
    for y in range(10, 80, 20):
        for x in range(10, 80, 20):
            h[y : y + 10, x : x + 10] = rng.uniform(1.0, 1.5, (10, 10))
            e[y : y + 10, x : x + 10] = rng.uniform(0.0, 0.1, (10, 10))
    h[:, 90:] = e[:, 90:] = 0.0
    stains = stains / np.linalg.norm(stains, axis=0)
    od = strength * np.stack([h, e], axis=-1) @ stains.T
    return np.clip(np.rint(240 * np.exp(-od) - 1), 0, 255).astype(np.uint8)


def test_recovers_stain_vectors_haematoxylin_first():
    norm = MacenkoNormalizer().fit([_slide(HE_A)])
    truth = HE_A / np.linalg.norm(HE_A, axis=0)
    assert ((norm.stain_matrix * truth).sum(axis=0) > 0.99).all()


def test_transform_moves_other_staining_to_reference():
    reference, other = _slide(HE_A), _slide(HE_B, strength=0.7)
    out = MacenkoNormalizer().fit([reference]).transform(other)
    assert out.dtype == np.uint8 and out.shape == other.shape

    def error(img):
        return np.abs(img.astype(int) - reference).mean()

    assert error(out) < 0.25 * error(other)


def test_reference_image_is_almost_unchanged():
    img = _slide(HE_A)
    out = MacenkoNormalizer().fit([img]).transform(img)
    assert np.abs(out.astype(int) - img).mean() < 2


@pytest.mark.parametrize("value", [0, 128, 255])
def test_flat_tiles_are_returned_unchanged(value):
    norm = MacenkoNormalizer().fit([_slide(HE_A)])
    tile = np.full((64, 64, 3), value, np.uint8)
    assert np.array_equal(norm.transform(tile), tile)


def test_fit_ignores_blank_images_and_rejects_only_blank():
    blank = np.full((64, 64, 3), 255, np.uint8)
    a = MacenkoNormalizer().fit([_slide(HE_A)])
    b = MacenkoNormalizer().fit([blank, _slide(HE_A)])
    np.testing.assert_allclose(a.stain_matrix, b.stain_matrix)
    with pytest.raises(ValueError):
        MacenkoNormalizer().fit([blank])


def test_save_load_roundtrip_and_unfitted_error(tmp_path):
    norm = build_stain_normalizer("macenko", [_slide(HE_A)])
    norm.save(tmp_path / "stain_reference.npz")
    img = _slide(HE_B)
    loaded = MacenkoNormalizer.load(tmp_path / "stain_reference.npz")
    assert np.array_equal(norm.transform(img), loaded.transform(img))
    with pytest.raises(RuntimeError):
        MacenkoNormalizer().transform(img)
