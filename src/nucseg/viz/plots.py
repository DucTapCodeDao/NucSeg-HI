"""Training curves and result charts. OWNER: M4. STATUS: TODO"""

from __future__ import annotations

from nucseg.utils.notimpl import todo


def plot_training_curves(metrics_csv: str, out_path: str) -> None:
    """Train loss + val Dice vs step from outputs/<exp>/seed<k>/metrics.csv. TODO(M4)."""
    raise todo("M4", "plot_training_curves")


def plot_results_bar(table_csv: str, metric: str, out_path: str) -> None:
    """Bar chart mean ± std per experiment (loss study, architecture study). TODO(M4)."""
    raise todo("M4", "plot_results_bar")


def plot_per_organ(per_image_csv: str, out_path: str) -> None:
    """Dice per organ (box plot), supports the per-organ error analysis. TODO(M4)."""
    raise todo("M4", "plot_per_organ")
