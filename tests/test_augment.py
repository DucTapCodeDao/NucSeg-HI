"""Augmentation (M5): geometry applied identically, labels preserved."""

import numpy as np

from nucseg.data.augment import build_augmentation


def _sample():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    mask[10:30, 10:30] = 1
    mask[10, 10:30] = 2
    return img, mask, np.zeros((64, 64), np.uint8)


def test_disabled_is_identity():
    img, mask, ign = _sample()
    out = build_augmentation({"enabled": False})(img, mask, ign)
    assert all(np.array_equal(a, b) for a, b in zip(out, (img, mask, ign)))


def test_default_keeps_types_and_labels(repo_root):
    import yaml

    cfg = yaml.safe_load((repo_root / "configs/augment/default.yaml").read_text())["augment"]
    aug = build_augmentation(cfg, seed=0)
    for _ in range(20):
        img, mask, ign = aug(*_sample())
        assert img.dtype == np.uint8 and img.shape == (64, 64, 3)
        assert mask.shape == (64, 64) and set(np.unique(mask)) <= {0, 1, 2}
        assert ign.shape == (64, 64)
