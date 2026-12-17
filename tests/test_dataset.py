"""Unit tests for PatchDataset and FullImageDataset (M1-08, M1-09)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from nucseg.data.dataset import FullImageDataset, PatchDataset, denormalize
from nucseg.utils.io import processed_paths, write_instance_mask, write_label_u8, write_rgb


def _make_sample(
    root,
    dataset: str,
    image_id: str,
    shape: tuple[int, int] = (40, 48),
    max_inst_id: int = 3,
    ignore_mask: np.ndarray | None = None,
) -> None:
    h, w = shape
    paths = processed_paths(root, dataset, image_id)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = 120
    img[..., 1] = 80
    img[..., 2] = 160

    inst = np.zeros((h, w), dtype=np.uint16)
    inst[2:10, 2:10] = 1
    inst[12:18, 12:18] = max_inst_id

    sem3 = np.zeros((h, w), dtype=np.uint8)
    sem3[inst > 0] = 1
    sem3[2, 2:10] = 2

    write_rgb(paths["images"], img)
    write_instance_mask(paths["inst_masks"], inst)
    write_label_u8(paths["sem3_masks"], sem3)
    if ignore_mask is not None:
        write_label_u8(paths["ignore_masks"], ignore_mask.astype(np.uint8))


def test_patch_dataset_contract_and_dataloader(tmp_path):
    _make_sample(tmp_path, "toy", "s1", shape=(48, 48))
    _make_sample(tmp_path, "toy", "s2", shape=(48, 48))

    for cache in (True, False):
        ds = PatchDataset(
            tmp_path, "toy", ["s1", "s2"], crop_size=16, samples_per_epoch=6, cache=cache
        )
        assert len(ds) == 6
        sample = ds[0]
        assert set(sample) == {"image", "mask", "ignore", "id"}
        assert sample["image"].dtype == torch.float32 and sample["image"].shape == (3, 16, 16)
        assert sample["mask"].dtype == torch.int64 and sample["mask"].shape == (16, 16)
        assert sample["ignore"].dtype == torch.bool and sample["ignore"].shape == (16, 16)
        assert not torch.any(sample["ignore"])
        assert sample["id"] in {"s1", "s2"}

        batch = next(iter(DataLoader(ds, batch_size=2)))
        assert batch["image"].shape == (2, 3, 16, 16)
        assert batch["mask"].shape == (2, 16, 16)
        assert batch["ignore"].shape == (2, 16, 16)


def test_patch_dataset_pads_small_images_with_ignore_true(tmp_path):
    _make_sample(tmp_path, "toy", "tiny", shape=(10, 12))
    ds = PatchDataset(tmp_path, "toy", ["tiny"], crop_size=16, samples_per_epoch=2)
    sample = ds[0]
    assert sample["image"].shape == (3, 16, 16)
    assert torch.all(sample["ignore"][10:, :])
    assert torch.all(sample["ignore"][:, 12:])
    assert not torch.any(sample["ignore"][:10, :12])
    assert torch.all(sample["mask"][10:, :] == 0)
    assert torch.all(sample["mask"][:, 12:] == 0)


def test_patch_dataset_stain_order_cache_isolation_and_negative_strides(tmp_path):
    _make_sample(tmp_path, "toy", "s1", shape=(24, 24))
    events: list[str] = []

    class DummyStain:
        def transform(self, image: np.ndarray) -> np.ndarray:
            events.append("stain")
            out = image.copy()
            out[..., 0] = 200
            return out

    def flip_and_mutate(img: np.ndarray, mask: np.ndarray, ignore: np.ndarray):
        events.append("transform")
        # Return negative-stride flipped views and mutate input copy in-place
        img_flip = img[:, ::-1, :]
        img[0, 0, :] = 0
        return img_flip, mask[:, ::-1], ignore[:, ::-1]

    ds = PatchDataset(
        tmp_path,
        "toy",
        ["s1"],
        crop_size=16,
        samples_per_epoch=2,
        transform=flip_and_mutate,
        stain_normalizer=DummyStain(),
        cache=True,
    )
    cached_before = ds._cache[0][0].copy()
    sample = ds[0]
    assert events == ["stain", "transform"]
    assert sample["image"].is_contiguous()
    assert sample["mask"].is_contiguous()
    assert sample["ignore"].is_contiguous()
    # Original cached image must remain untouched (channel 0 still 120, not 200 or 0)
    assert np.array_equal(ds._cache[0][0], cached_before)
    assert int(denormalize(sample["image"].permute(1, 2, 0).numpy())[5, 5, 0]) == pytest.approx(
        200, abs=2
    )


def test_ignore_mask_loaded_when_present(tmp_path):
    ign = np.zeros((24, 24), dtype=np.uint8)
    ign[:, :4] = 1
    _make_sample(tmp_path, "toy", "with_ign", shape=(24, 24), ignore_mask=ign)

    full = FullImageDataset(tmp_path, "toy", ["with_ign"])
    s = full[0]
    assert torch.all(s["ignore"][:, :4])
    assert not torch.any(s["ignore"][:, 4:])


def test_full_image_dataset_contract_16bit_inst_and_stain(tmp_path):
    _make_sample(tmp_path, "toy", "big", shape=(28, 36), max_inst_id=312)
    ds = FullImageDataset(
        tmp_path,
        "toy",
        ["big"],
        stain_normalizer=lambda im: np.clip(im.astype(np.int16) + 10, 0, 255).astype(np.uint8),
    )
    assert len(ds) == 1
    sample = ds[0]
    assert set(sample) == {"image", "mask", "ignore", "inst", "id"}
    assert sample["image"].dtype == torch.float32 and sample["image"].shape == (3, 28, 36)
    assert sample["mask"].dtype == torch.int64 and sample["mask"].shape == (28, 36)
    assert sample["ignore"].dtype == torch.bool and sample["ignore"].shape == (28, 36)
    assert sample["inst"].dtype == torch.int64 and sample["inst"].shape == (28, 36)
    assert int(sample["inst"].max()) == 312
    assert sample["id"] == "big"

    batch = next(iter(DataLoader(ds, batch_size=1)))
    assert batch["inst"].shape == (1, 28, 36)


def test_dataset_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="ids"):
        PatchDataset(tmp_path, "toy", [])
    with pytest.raises(ValueError, match="ids"):
        FullImageDataset(tmp_path, "toy", [])
    _make_sample(tmp_path, "toy", "s1", shape=(16, 16))
    with pytest.raises(ValueError, match="crop_size"):
        PatchDataset(tmp_path, "toy", ["s1"], crop_size=0)
    with pytest.raises(ValueError, match="samples_per_epoch"):
        PatchDataset(tmp_path, "toy", ["s1"], samples_per_epoch=0)
