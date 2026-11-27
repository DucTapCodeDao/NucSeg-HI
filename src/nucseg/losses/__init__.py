"""Loss functions (plan Mục 4.3 Bước 1). OWNER: M5.

Contract for EVERY loss (tests/test_losses.py):
    loss = build_loss(cfg["loss"])
    value = loss(logits, target, ignore=None, batch=None)
        logits: (B, C, H, W) float raw logits
        target: (B, H, W) int64 in {0..C-1}
        ignore: (B, H, W) bool or None — True pixels contribute NOTHING
        batch : the full batch dict (for extras such as precomputed distance maps)
    -> scalar tensor, differentiable, finite
"""

from __future__ import annotations

from nucseg.utils.registry import Registry

LOSSES = Registry("loss")

from . import boundary, combo, cross_entropy, dice  # noqa: E402,F401


def build_loss(loss_cfg: dict):
    cfg = dict(loss_cfg)
    name = cfg.pop("name")
    return LOSSES.build(name, **cfg)


__all__ = ["LOSSES", "build_loss"]
