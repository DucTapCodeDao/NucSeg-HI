"""Model zoo. Each architecture = one file + one YAML (configs/model/*.yaml).

Contract for EVERY model (tests/test_models.py checks it):
    model = build_model(cfg["model"])          # in_channels=3, num_classes=3
    logits = model(x)                          # x: (B, 3, H, W), H = W = 256 (multiple of 32)
    logits.shape == (B, num_classes, H, W)     # raw logits, NO softmax inside the model

Owners: FCN -> M1, U-Net -> M2, U-Net++ -> M3, Attention U-Net -> M4,
smp fallback -> M2.
"""

from __future__ import annotations

from nucseg.utils.registry import Registry

MODELS = Registry("model")

# Import modules so their @MODELS.register decorators run.
from . import attention_unet, fcn, smp_models, unet, unetpp  # noqa: E402,F401


def build_model(model_cfg: dict):
    """``model_cfg`` = the ``model`` section: {name: ..., <kwargs for the class>}."""
    cfg = dict(model_cfg)
    name = cfg.pop("name")
    return MODELS.build(name, **cfg)


__all__ = ["MODELS", "build_model"]
