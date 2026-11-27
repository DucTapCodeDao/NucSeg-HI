"""Loss contract (M5)."""

import pytest

torch = pytest.importorskip("torch")

from nucseg.losses import build_loss  # noqa: E402

LOSS_CFGS = {
    "ce": {"name": "ce"},
    "dice": {"name": "dice"},
    "boundary": {"name": "boundary"},
    "ce_dice": {"name": "combo", "terms": [{"name": "ce", "weight": 1}, {"name": "dice", "weight": 1}]},
}


def _batch():
    target = torch.zeros(2, 32, 32, dtype=torch.long)
    target[:, 8:20, 8:20] = 1
    target[:, 8, 8:20] = 2
    return target


@pytest.mark.parametrize("key", LOSS_CFGS)
def test_finite_and_differentiable(key):
    loss = build_loss(LOSS_CFGS[key])
    logits = torch.randn(2, 3, 32, 32, requires_grad=True)
    value = loss(logits, _batch())
    assert value.ndim == 0 and torch.isfinite(value)
    value.backward()
    assert logits.grad is not None


@pytest.mark.parametrize("key", ["ce", "dice", "ce_dice"])
def test_perfect_prediction_is_better(key):
    loss = build_loss(LOSS_CFGS[key])
    t = _batch()
    good = torch.nn.functional.one_hot(t, 3).permute(0, 3, 1, 2).float() * 20
    bad = torch.roll(good, shifts=10, dims=-1)
    assert loss(good, t) < loss(bad, t)


@pytest.mark.parametrize("key", ["ce", "dice"])
def test_ignore_mask_removes_pixels(key):
    loss = build_loss(LOSS_CFGS[key])
    t = _batch()
    logits = torch.nn.functional.one_hot(t, 3).permute(0, 3, 1, 2).float() * 20
    logits[:, :, :16] = -logits[:, :, :16]          # wrong in the top half
    ignore = torch.zeros_like(t, dtype=torch.bool)
    ignore[:, :16] = True                            # ...but the top half is ignored
    assert loss(logits, t, ignore=ignore) < loss(logits, t)
