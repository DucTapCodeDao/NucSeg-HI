"""Small helpers shared by scripts.

STATUS: implemented (repo setup).
"""

from __future__ import annotations

import datetime as _dt
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def count_parameters(model, trainable_only: bool = True) -> int:
    """Number of parameters (goes into the results table, Mục 4.1 of the plan)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def git_commit_hash(short: bool = True) -> str:
    """Current git commit, or 'unknown' outside a repository. Saved with every run."""
    cmd = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        return subprocess.check_output(cmd, cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def run_dir(output_root: str | Path, experiment: str, seed: int) -> Path:
    """Canonical output folder: outputs/<experiment>/seed<k>/."""
    return Path(output_root) / experiment / f"seed{seed}"


def get_device(prefer: str = "cuda"):
    import torch

    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
