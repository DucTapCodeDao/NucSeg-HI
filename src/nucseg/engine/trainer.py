"""The ONE training loop shared by every model and loss (plan Mục 4.1).

OWNER: M2
STATUS: implemented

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

import math
import time
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from nucseg.data.augment import build_augmentation
from nucseg.data.dataset import FullImageDataset, PatchDataset
from nucseg.data.splits import load_split
from nucseg.data.stain import build_stain_normalizer
from nucseg.engine.checkpoint import load_checkpoint, save_checkpoint
from nucseg.engine.evaluator import evaluate
from nucseg.engine.logger import CSVLogger
from nucseg.engine.optim import build_optimizer, build_scheduler
from nucseg.losses import build_loss
from nucseg.models import build_model
from nucseg.utils.config import save_config
from nucseg.utils.io import processed_paths, read_rgb, write_json
from nucseg.utils.misc import count_parameters, get_device, git_commit_hash, run_dir
from nucseg.utils.seed import set_seed, worker_init_fn


def _to_device(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()
    }


def _is_better(value: float, best: float | None, mode: str) -> bool:
    if best is None:
        return True
    return value > best if mode == "max" else value < best


def _train_images(cfg, ids) -> list | None:
    """Training images for fitting a stain normaliser (only read when it is needed)."""
    if cfg.data.stain_norm in (None, "none", False):
        return None
    return [
        read_rgb(processed_paths(cfg.paths.data_root, cfg.data.dataset, i)["images"]) for i in ids
    ]


def train(cfg, resume: str | None = None) -> dict:
    """Train one (config, seed) run and return the summary dict."""
    # 1. seed, run folder, config snapshot ------------------------------------------------
    set_seed(cfg.seed)
    device = get_device("cuda")
    run = run_dir(cfg.paths.output_root, cfg.experiment.name, cfg.seed)
    ckpt_dir = run / "checkpoints"
    run.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run / "config.yaml")
    if not resume:  # a fresh run must not append to the log of an older one
        (run / "metrics.csv").unlink(missing_ok=True)

    # 2. data ------------------------------------------------------------------------------
    data = cfg.data
    train_ids = load_split(data.dataset, "train")
    val_ids = load_split(data.dataset, "val")
    stain = build_stain_normalizer(data.stain_norm, _train_images(cfg, train_ids))
    train_ds = PatchDataset(
        cfg.paths.data_root,
        data.dataset,
        train_ids,
        crop_size=data.crop_size,
        samples_per_epoch=data.samples_per_epoch,
        transform=build_augmentation(cfg.get("augment"), seed=cfg.seed),
        stain_normalizer=stain,
    )
    val_ds = FullImageDataset(cfg.paths.data_root, data.dataset, val_ids, stain_normalizer=stain)
    generator = torch.Generator().manual_seed(int(cfg.seed))
    loader = DataLoader(
        train_ds,
        batch_size=data.batch_size,
        shuffle=True,
        num_workers=data.num_workers,
        worker_init_fn=worker_init_fn,
        generator=generator,
        drop_last=True,
        pin_memory=device.type == "cuda",
        persistent_workers=data.num_workers > 0,
    )

    # 3. model, loss, optimiser ------------------------------------------------------------
    tr = cfg.train
    model = build_model(cfg.model).to(device)
    loss_fn = build_loss(cfg.loss)
    if hasattr(loss_fn, "to"):
        loss_fn = loss_fn.to(device)
    n_params = count_parameters(model)
    optimizer = build_optimizer(model.parameters(), tr.optimizer)
    scheduler = build_scheduler(optimizer, tr.scheduler, tr.max_steps)
    use_amp = bool(tr.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    monitor = tr.checkpoint.monitor  # e.g. "val/dice"
    mode = tr.checkpoint.mode
    es = tr.get("early_stopping", {})
    es_on = bool(es.get("enabled", False))
    patience = int(es.get("patience_evals", 10))

    step, best, best_step, best_metrics, bad_evals, prev_minutes = 0, None, 0, {}, 0, 0.0
    if resume:
        state = load_checkpoint(resume, model, optimizer, scheduler, scaler, map_location=device)
        step, best = int(state["step"]), state.get("best_metric")
        extra = state.get("extra") or {}
        best_step = int(extra.get("best_step", 0))
        best_metrics = dict(extra.get("best_metrics", {}))
        bad_evals = int(extra.get("bad_evals", 0))
        prev_minutes = float(extra.get("train_time_min", 0.0))
        print(f"Resumed from {resume} at step {step}")
    elif tr.get("init_from"):
        load_checkpoint(tr.init_from, model, map_location=device)
        print(f"Initialised weights from {tr.init_from}")

    write_json(
        run / "run_info.json",
        {
            "git_commit": git_commit_hash(),
            "n_params": n_params,
            "device": str(device),
            "started": datetime.now().isoformat(timespec="seconds"),
            "resumed_from": resume,
        },
    )
    log_cfg = cfg.get("logging", {})
    logger = CSVLogger(
        run,
        use_wandb=bool(log_cfg.get("wandb", False)),
        wandb_kwargs={
            "project": log_cfg.get("wandb_project", "nucseg-hi"),
            "name": f"{cfg.experiment.name}-seed{cfg.seed}",
            "config": cfg.to_dict(),
        },
    )

    # 4-6. step-based loop -----------------------------------------------------------------
    t0 = time.time()

    def minutes() -> float:
        return prev_minutes + (time.time() - t0) / 60.0

    def checkpoint_extra() -> dict:
        return {
            "best_step": best_step,
            "best_metrics": best_metrics,
            "bad_evals": bad_evals,
            "train_time_min": minutes(),
        }

    run_sum, run_n, term_sum = 0.0, 0, {}
    stop = False
    model.train()
    while step < tr.max_steps and not stop:
        for batch in loader:
            batch = _to_device(batch, device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(batch["image"])
            loss = loss_fn(logits.float(), batch["mask"], batch["ignore"], batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}) at step {step}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            if hasattr(loss_fn, "set_progress"):
                loss_fn.set_progress(step / tr.max_steps)

            run_sum += float(loss.detach())
            run_n += 1
            for name, value in getattr(loss_fn, "last_terms", {}).items():
                term_sum[name] = term_sum.get(name, 0.0) + value
            if step % tr.log_every == 0:
                metrics = {"loss": run_sum / run_n, "lr": optimizer.param_groups[0]["lr"]}
                metrics.update({f"loss_{k}": v / run_n for k, v in term_sum.items()})
                logger.log(step, metrics, split="train")
                print(f"step {step}/{tr.max_steps} loss {metrics['loss']:.4f}")
                run_sum, run_n, term_sum = 0.0, 0, {}

            # 5. validation on FULL images, checkpointing ----------------------------------
            if step % tr.val_every == 0 or step == tr.max_steps:
                res = evaluate(model, val_ds, cfg, instance=bool(cfg.eval.instance_metrics))
                model.train()
                val = {k: v for k, v in res.items() if k != "per_image"}
                logger.log(step, val, split="val")
                current = val[monitor.split("/", 1)[1]]
                print(f"step {step}: " + ", ".join(f"val/{k} {v:.4f}" for k, v in val.items()))
                if _is_better(current, best, mode):
                    best, best_step, bad_evals = current, step, 0
                    best_metrics = {f"val/{k}": v for k, v in val.items()}
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        step=step,
                        best_metric=best,
                        extra=checkpoint_extra(),
                    )
                else:
                    bad_evals += 1
                if tr.checkpoint.get("save_last", True):
                    save_checkpoint(
                        ckpt_dir / "last.pt",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        step=step,
                        best_metric=best,
                        extra=checkpoint_extra(),
                    )
                if es_on and bad_evals >= patience:  # 6. early stopping
                    print(f"Early stopping at step {step} (no improvement in {patience} evals)")
                    stop = True
            if stop or step >= tr.max_steps:
                break
    logger.close()

    # 7. summary.json ----------------------------------------------------------------------
    summary = {
        "experiment": cfg.experiment.name,
        "group": cfg.experiment.get("group", "default"),
        "seed": int(cfg.seed),
        "best_step": best_step,
        "val/dice": best_metrics.get("val/dice", math.nan),
        "val/iou": best_metrics.get("val/iou", math.nan),
        "n_params": n_params,
        "train_time_min": round(minutes(), 2),
        "git_commit": git_commit_hash(),
    }
    for key in ("val/aji", "val/pq"):
        if key in best_metrics:
            summary[key] = best_metrics[key]
    write_json(run / "summary.json", summary)
    return summary
