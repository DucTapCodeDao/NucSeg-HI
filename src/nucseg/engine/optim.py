"""Optimizer + LR schedule from config. Identical for all models (fairness, Mục 4.1).

STATUS: implemented (repo setup). Owner for changes: M2.
"""

from __future__ import annotations

import math

import torch


def build_optimizer(params, cfg: dict) -> torch.optim.Optimizer:
    name = cfg.get("name", "adamw").lower()
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("weight_decay", 1e-4))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=float(cfg.get("momentum", 0.9)),
                               weight_decay=wd, nesterov=True)
    raise ValueError(f"Unknown optimizer {name!r}")


def build_scheduler(optimizer, cfg: dict, max_steps: int):
    """Step-based schedule: call ``scheduler.step()`` once per training step."""
    name = cfg.get("name", "cosine").lower()
    warmup = int(cfg.get("warmup_steps", 0))
    min_ratio = float(cfg.get("min_lr_ratio", 0.01))

    def lr_lambda(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        if name == "constant":
            return 1.0
        progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        if name == "cosine":
            return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
        if name == "poly":
            return max(min_ratio, (1 - progress) ** 0.9)
        raise ValueError(f"Unknown scheduler {name!r}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
