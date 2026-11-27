"""Run logging: CSV always (works offline on Colab), optional Weights & Biases.

STATUS: implemented (repo setup). Owner for changes: M2.
Each run folder outputs/<experiment>/seed<k>/ contains:
    config.yaml       fully-resolved config (nucseg.utils.config.save_config)
    metrics.csv       one row per log event: step, split, key, value
    run_info.json     git commit, start/end time, device, n_params
    summary.json      final numbers, read by scripts/aggregate_results.py
    checkpoints/      best.pt, last.pt
    predictions/      (optional) full-image predictions for analysis
"""

from __future__ import annotations

import csv
from pathlib import Path


class CSVLogger:
    def __init__(self, run_dir: str | Path, use_wandb: bool = False,
                 wandb_kwargs: dict | None = None) -> None:
        self.path = Path(run_dir) / "metrics.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self._f = open(self.path, "a", newline="", encoding="utf-8")  # append: resume-safe
        self._w = csv.writer(self._f)
        if new:
            self._w.writerow(["step", "split", "key", "value"])
        self._wandb = None
        if use_wandb:
            import wandb  # optional dependency

            self._wandb = wandb.init(**(wandb_kwargs or {}))

    def log(self, step: int, metrics: dict[str, float], split: str = "train") -> None:
        for key, value in metrics.items():
            self._w.writerow([step, split, key, float(value)])
        self._f.flush()
        if self._wandb is not None:
            self._wandb.log({f"{split}/{k}": v for k, v in metrics.items()}, step=step)

    def close(self) -> None:
        self._f.close()
        if self._wandb is not None:
            self._wandb.finish()
