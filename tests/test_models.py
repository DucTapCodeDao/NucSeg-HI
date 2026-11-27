"""Model contract (M1-M4): (B,3,H,W) -> (B,3,H,W) logits, trainable, any H=W multiple of 32."""

import pytest

torch = pytest.importorskip("torch")

from nucseg.models import build_model  # noqa: E402
from nucseg.utils.misc import count_parameters  # noqa: E402

OWN_MODELS = ["fcn", "unet", "unetpp", "attention_unet"]


@pytest.mark.parametrize("name", OWN_MODELS)
@pytest.mark.parametrize("size", [64, 256])
def test_output_shape(name, size):
    model = build_model({"name": name, "in_channels": 3, "num_classes": 3, "base_channels": 8, "depth": 4})
    out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 3, size, size)


@pytest.mark.parametrize("name", OWN_MODELS)
def test_backward_and_params(name):
    model = build_model({"name": name, "num_classes": 3, "base_channels": 8, "depth": 4})
    out = model(torch.randn(1, 3, 64, 64))
    out.mean().backward()
    assert count_parameters(model) > 0
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_unetpp_deep_supervision_returns_single_tensor():
    model = build_model({"name": "unetpp", "base_channels": 8, "depth": 4, "deep_supervision": True})
    model.eval()
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 3, 64, 64)
