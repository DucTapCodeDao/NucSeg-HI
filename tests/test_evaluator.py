"""M2-08: evaluate() returns per-image and mean Dice / IoU on full images."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from nucseg.engine.evaluator import evaluate, predict_full_image
from nucseg.utils.config import Config


class _FakeFullImages:
    """Minimal stand-in for FullImageDataset (no files needed)."""

    def __init__(self, n: int = 2, h: int = 70, w: int = 50) -> None:
        g = torch.Generator().manual_seed(0)
        self.items = [
            {
                "image": torch.rand(3, h, w, generator=g),
                "mask": torch.randint(0, 3, (h, w), generator=g),
                "ignore": torch.zeros(h, w, dtype=torch.bool),
                "id": f"img{i}",
            }
            for i in range(n)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def _cfg() -> Config:
    return Config(
        inference=Config(tile_size=32, overlap=8, blend="gaussian", tta=False),
        postprocess=Config(method="cc"),
    )


def test_predict_full_image_shape_and_probabilities():
    model = nn.Conv2d(3, 3, 1)  # logits in, no softmax: evaluator must apply it
    probs = predict_full_image(model, torch.rand(3, 70, 50), _cfg())
    assert probs.shape == (3, 70, 50)
    assert torch.allclose(probs.sum(0), torch.ones(70, 50), atol=1e-4)


def test_evaluate_returns_means_and_per_image():
    model = nn.Conv2d(3, 3, 1)
    model.train()
    res = evaluate(model, _FakeFullImages(), _cfg())
    assert set(res) >= {"dice", "iou", "per_image"}
    assert len(res["per_image"]) == 2
    for rec in res["per_image"]:
        assert {"id", "organ", "dice", "iou"} <= set(rec)
        assert 0.0 <= rec["dice"] <= 1.0 and 0.0 <= rec["iou"] <= 1.0
    mean_dice = sum(r["dice"] for r in res["per_image"]) / 2
    assert res["dice"] == pytest.approx(mean_dice)
    assert model.training  # evaluate must restore the training mode
