"""Reproducibility helpers.

STATUS: implemented (repo setup).
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch (if installed).

    ``deterministic=True`` makes cuDNN deterministic (slower). The plan reports
    mean ± std over 3 seeds, so full determinism is not required; it is useful
    when debugging.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is optional for data-only scripts
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker a different, reproducible numpy/random seed."""
    try:
        import torch

        base = torch.initial_seed() % 2**32
    except ImportError:  # pragma: no cover
        base = 0
    np.random.seed(base + worker_id)
    random.seed(base + worker_id)
