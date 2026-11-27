"""The ONE training loop shared by every model and loss (plan Mục 4.1).

OWNER: M2
STATUS: TODO (structure and responsibilities fixed below)

Responsibilities of ``train(cfg)``:
  1. set_seed(cfg.seed); run_dir = outputs/<experiment.name>/seed<seed>/
     save_config(cfg, run_dir/"config.yaml"); write run_info.json (git hash, n_params)
  2. ids = load_split(cfg.data.dataset, "train" / "val")
     stain = build_stain_normalizer(cfg.data.stain_norm, train images)          [M5]
     train_ds = PatchDataset(..., transform=build_augmentation(cfg.augment))    [M1, M5]
     val_ds   = FullImageDataset(...)                                           [M1]
  3. model = build_model(cfg.model); loss_fn = build_loss(cfg.loss)             [M1-M5]
     optimizer / scheduler from nucseg.engine.optim (same for every run)
     optional: cfg.train.init_from = checkpoint to fine-tune from (pretrain NuInsSeg, M3)
  4. step-based loop for cfg.train.max_steps (NOT epochs, so every run gets the
     same number of updates): AMP, grad clipping, ``loss_fn.set_progress(step/max)``
     if the loss has it, log train loss (+ each combo term) every cfg.train.log_every
  5. every cfg.train.val_every steps: nucseg.engine.evaluator.evaluate(model, val_ds, cfg)
     -> val/dice, val/iou on FULL images; keep best.pt by cfg.train.checkpoint.monitor;
     always save last.pt (resume after a Colab disconnect with ``--resume``)
  6. optional early stopping (cfg.train.early_stopping)
  7. at the end write run_dir/"summary.json":
       {"experiment", "group", "seed", "best_step", "val/dice", "val/iou", "n_params",
        "train_time_min", "git_commit"}
     scripts/aggregate_results.py builds the results tables from these files.

Week-3 milestone (plan Mục 6): the first U-Net run gives a validation Dice and an
estimate of minutes per run -> fill docs/compute_budget.md.
"""

from __future__ import annotations

from nucseg.utils.notimpl import todo


def train(cfg, resume: str | None = None) -> dict:
    """Train one (config, seed) run and return the summary dict. TODO(M2)."""
    raise todo("M2", "train")
