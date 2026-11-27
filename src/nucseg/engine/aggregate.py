"""Collect summary.json files of all runs -> mean ± std tables (plan Mục 2, 8.3).

STATUS: implemented (repo setup).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DEFAULT_METRICS = ("val/dice", "val/iou", "val/aji", "val/pq",
                   "test/dice", "test/iou", "test/aji", "test/pq")


def collect_summaries(output_root: str | Path = "outputs") -> pd.DataFrame:
    rows = []
    for path in sorted(Path(output_root).glob("*/seed*/summary.json")):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        row.setdefault("experiment", path.parent.parent.name)
        row.setdefault("seed", path.parent.name.replace("seed", ""))
        rows.append(row)
    return pd.DataFrame(rows)


def mean_std_table(df: pd.DataFrame, metrics=DEFAULT_METRICS,
                   group: str = "experiment") -> pd.DataFrame:
    """One row per experiment: n_seeds, n_params_M, and '<metric>' as 'mean ± std'."""
    if df.empty:
        return df
    metrics = [m for m in metrics if m in df.columns]
    out = []
    for name, g in df.groupby(group):
        row = {group: name, "n_seeds": len(g)}
        if "n_params" in g:
            row["n_params_M"] = round(float(g["n_params"].iloc[0]) / 1e6, 2)
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            if len(vals):
                std = vals.std(ddof=1) if len(vals) > 1 else 0.0
                row[m] = f"{vals.mean():.4f} ± {std:.4f}"
        out.append(row)
    return pd.DataFrame(out)
