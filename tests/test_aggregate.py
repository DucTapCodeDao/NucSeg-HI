"""Results aggregation (runs now)."""

import json

import pytest

pd = pytest.importorskip("pandas")

from nucseg.engine.aggregate import collect_summaries, mean_std_table  # noqa: E402


def test_mean_std(tmp_path):
    for seed, dice in enumerate([0.80, 0.82, 0.84]):
        d = tmp_path / "s1_unet_ce" / f"seed{seed}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"group": "step1_loss", "val/dice": dice,
                                                    "n_params": 7_760_000}))
    table = mean_std_table(collect_summaries(tmp_path))
    row = table.iloc[0]
    assert row["n_seeds"] == 3 and row["val/dice"] == "0.8200 ± 0.0200"
