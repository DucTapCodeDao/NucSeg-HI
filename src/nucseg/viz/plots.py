"""Training curves and result charts. OWNER: M4. STATUS: implemented."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

_MEAN_STD_RE = re.compile(
    r"^\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*(?:±|\+/-)\s*"
    r"([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*$"
)


def _read_csv(csv_path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {path}")
        fieldnames = [name.strip() for name in reader.fieldnames]
        rows = [
            {k.strip(): (v.strip() if v is not None else "") for k, v in row.items() if k}
            for row in reader
        ]
    if not rows:
        raise ValueError(f"CSV file has no data rows: {path}")
    return fieldnames, rows


def _pick_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {name.lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in fieldnames:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _save_figure(fig: Figure, out_path: str | Path) -> None:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=150, bbox_inches="tight")


def plot_training_curves(metrics_csv: str | Path, out_path: str | Path) -> None:
    """Train loss + val Dice vs step from outputs/<exp>/seed<k>/metrics.csv."""
    fieldnames, rows = _read_csv(metrics_csv)
    x_col = _pick_column(fieldnames, ("step", "epoch", "iter", "iteration"))
    train_loss_col = _pick_column(fieldnames, ("train_loss", "loss", "train/loss"))
    val_loss_col = _pick_column(fieldnames, ("val_loss", "val/loss"))
    val_dice_col = _pick_column(fieldnames, ("val_dice", "dice", "val/dice", "val_mean_dice"))

    if train_loss_col is None and val_dice_col is None:
        raise ValueError(
            f"Expected train loss or val dice column in {metrics_csv}, got {fieldnames}"
        )

    x_label = x_col.capitalize() if x_col else "Step"

    def _extract_series(y_col: str | None) -> tuple[list[float], list[float]]:
        if y_col is None:
            return [], []
        xs: list[float] = []
        ys: list[float] = []
        for idx, row in enumerate(rows):
            x_val = _to_float(row.get(x_col)) if x_col else float(idx)
            y_val = _to_float(row.get(y_col))
            if x_val is not None and y_val is not None:
                xs.append(x_val)
                ys.append(y_val)
        return xs, ys

    fig = Figure(figsize=(10, 4), dpi=150)
    FigureCanvasAgg(fig)
    ax_loss, ax_dice = fig.subplots(1, 2)

    tx, ty = _extract_series(train_loss_col)
    vx, vy = _extract_series(val_loss_col)
    if tx:
        ax_loss.plot(tx, ty, label="Train loss", color="#1f77b4", linewidth=1.8)
    if vx:
        ax_loss.plot(vx, vy, label="Val loss", color="#ff7f0e", linewidth=1.8, linestyle="--")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel(x_label)
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    if tx or vx:
        ax_loss.legend()

    dx, dy = _extract_series(val_dice_col)
    if dx:
        ax_dice.plot(dx, dy, label="Val Dice", color="#2ca02c", linewidth=1.8)
        ax_dice.legend()
    ax_dice.set_title("Validation Dice")
    ax_dice.set_xlabel(x_label)
    ax_dice.set_ylabel("Dice")
    ax_dice.set_ylim(0.0, 1.05)
    ax_dice.grid(True, linestyle="--", alpha=0.4)

    _save_figure(fig, out_path)


def plot_results_bar(table_csv: str | Path, metric: str, out_path: str | Path) -> None:
    """Bar chart mean ± std per experiment (loss study, architecture study)."""
    fieldnames, rows = _read_csv(table_csv)
    exp_col = (
        _pick_column(fieldnames, ("exp", "experiment", "name", "model", "run", "method"))
        or fieldnames[0]
    )
    mean_col = _pick_column(fieldnames, (f"{metric}_mean", f"{metric}_avg"))
    std_col = _pick_column(fieldnames, (f"{metric}_std", f"{metric}_sd"))
    raw_col = _pick_column(fieldnames, (metric,))

    labels: list[str] = []
    means: list[float] = []
    stds: list[float] = []

    if mean_col is not None:
        for row in rows:
            m_val = _to_float(row.get(mean_col))
            if m_val is None:
                continue
            s_val = _to_float(row.get(std_col)) if std_col else 0.0
            labels.append(row.get(exp_col, ""))
            means.append(m_val)
            stds.append(s_val if s_val is not None else 0.0)
    elif raw_col is not None:
        grouped: dict[str, list[float]] = {}
        parsed_pairs: list[tuple[str, float, float]] = []
        for row in rows:
            exp_name = row.get(exp_col, "")
            raw_val = row.get(raw_col, "")
            match = _MEAN_STD_RE.match(raw_val)
            if match:
                parsed_pairs.append((exp_name, float(match.group(1)), float(match.group(2))))
            else:
                num = _to_float(raw_val)
                if num is not None:
                    grouped.setdefault(exp_name, []).append(num)

        if parsed_pairs:
            for exp_name, m_val, s_val in parsed_pairs:
                labels.append(exp_name)
                means.append(m_val)
                stds.append(s_val)
        else:
            for exp_name, vals in grouped.items():
                arr = np.asarray(vals, dtype=np.float64)
                labels.append(exp_name)
                means.append(float(arr.mean()))
                stds.append(float(arr.std(ddof=1)) if arr.size > 1 else 0.0)
    else:
        raise ValueError(f"Metric '{metric}' not found in {table_csv}; columns={fieldnames}")

    if not labels:
        raise ValueError(f"No valid numeric values found for metric '{metric}' in {table_csv}")

    fig = Figure(figsize=(max(6.0, 1.4 * len(labels)), 4.5), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    x_pos = np.arange(len(labels))
    bars = ax.bar(
        x_pos,
        means,
        yerr=stds,
        capsize=4,
        color="#4c78a8",
        edgecolor="#2b4c70",
        alpha=0.9,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
    )

    top_vals = [m + s for m, s in zip(means, stds, strict=True)]
    y_max = max(top_vals)
    y_offset = max(0.015 * y_max, 0.01)
    for bar, m_val, s_val in zip(bars, means, stds, strict=True):
        text = f"{m_val:.3f}±{s_val:.3f}" if s_val > 0 else f"{m_val:.3f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m_val + s_val + y_offset,
            text,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(x_pos)
    rotation = 25 if len(labels) > 4 or any(len(lbl) > 12 for lbl in labels) else 0
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by Experiment (mean ± std)")
    ax.set_ylim(0.0, max(y_max * 1.15, 1.05 if y_max <= 1.0 else y_max + 3 * y_offset))
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    _save_figure(fig, out_path)


def plot_per_organ(
    per_image_csv: str | Path,
    out_path: str | Path,
    metric: str = "dice",
) -> None:
    """Dice per organ (box plot), supports the per-organ error analysis."""
    fieldnames, rows = _read_csv(per_image_csv)
    organ_col = _pick_column(fieldnames, ("organ", "tissue", "site", "category", "group"))
    metric_col = _pick_column(fieldnames, (metric, "dice", "val_dice", "test_dice", "aji", "pq"))

    if organ_col is None or metric_col is None:
        raise ValueError(
            f"Expected organ and '{metric}' columns in {per_image_csv}, got {fieldnames}"
        )

    grouped: dict[str, list[float]] = {}
    for row in rows:
        organ = row.get(organ_col, "")
        val = _to_float(row.get(metric_col))
        if organ and val is not None:
            grouped.setdefault(organ, []).append(val)

    if not grouped:
        raise ValueError(f"No valid per-organ values found in {per_image_csv}")

    sorted_items = sorted(
        grouped.items(),
        key=lambda item: (-float(np.median(item[1])), item[0].lower()),
    )
    organs = [f"{name}\n(n={len(vals)})" for name, vals in sorted_items]
    data = [vals for _, vals in sorted_items]

    fig = Figure(figsize=(max(6.5, 1.15 * len(organs)), 4.5), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    bp = ax.boxplot(
        data,
        patch_artist=True,
        medianprops={"color": "#d62728", "linewidth": 1.8},
    )
    for box in bp["boxes"]:
        box.set(facecolor="#9ecae1", edgecolor="#2b4c70", alpha=0.8)

    rng = np.random.default_rng(0)
    for idx, vals in enumerate(data, start=1):
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(
            np.full(len(vals), idx, dtype=np.float64) + jitter,
            vals,
            color="#1f3b5c",
            s=18,
            alpha=0.75,
            zorder=3,
        )

    ax.set_xticks(range(1, len(organs) + 1))
    ax.set_xticklabels(organs, rotation=20, ha="right")
    ax.set_ylabel(metric_col.upper() if len(metric_col) <= 3 else metric_col.capitalize())
    ax.set_title(f"{metric_col.capitalize()} per Organ")
    all_vals = [v for vals in data for v in vals]
    if max(all_vals) <= 1.0 and min(all_vals) >= 0.0:
        ax.set_ylim(0.0, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    _save_figure(fig, out_path)
