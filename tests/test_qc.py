"""Unit tests for data quality-control statistics and reporting (M1-12)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from nucseg.data.qc import QC_CSV_COLUMNS, dataset_report, image_stats
from nucseg.data.targets import instance_to_sem3
from nucseg.utils.io import (
    processed_paths,
    write_instance_mask,
    write_json,
    write_label_u8,
    write_rgb,
)


def test_image_stats_touching_tiny_empty_and_ignore(two_touching_nuclei):
    sem = instance_to_sem3(two_touching_nuclei, boundary_width=1)
    stats = image_stats("touch", two_touching_nuclei, sem)
    assert stats["id"] == "touch"
    assert stats["n_nuclei"] == 3
    assert stats["n_touching"] == 2  # discs 1 & 2 touch; disc 3 is isolated
    assert stats["n_tiny"] == 0
    assert stats["fg_ratio"] == pytest.approx(float(np.mean(two_touching_nuclei > 0)))
    assert stats["boundary_ratio"] > 0.0
    assert stats["mean_area"] > 0.0
    assert stats["median_area"] > 0.0
    assert stats["ignored_ratio"] == 0.0
    assert stats["mask_aligned"] is True

    # Add a tiny (< 30 px) isolated nucleus and an ignore mask
    inst_tiny = two_touching_nuclei.copy()
    inst_tiny[2:5, 50:54] = 4  # 12 px < 30
    sem_tiny = instance_to_sem3(inst_tiny, boundary_width=1)
    ign = np.zeros_like(inst_tiny, dtype=bool)
    ign[:16, :] = True
    stats_tiny = image_stats("tiny", inst_tiny, sem_tiny, ignore=ign)
    assert stats_tiny["n_nuclei"] == 4
    assert stats_tiny["n_tiny"] == 1
    assert stats_tiny["ignored_ratio"] == pytest.approx(0.25)

    # Empty mask edge case
    empty = np.zeros((16, 16), dtype=np.uint16)
    empty_sem = np.zeros((16, 16), dtype=np.uint8)
    stats_empty = image_stats("empty", empty, empty_sem)
    assert stats_empty["n_nuclei"] == 0
    assert stats_empty["fg_ratio"] == 0.0
    assert stats_empty["boundary_ratio"] == 0.0
    assert stats_empty["mean_area"] == 0.0
    assert stats_empty["median_area"] == 0.0
    assert stats_empty["n_tiny"] == 0
    assert stats_empty["n_touching"] == 0
    assert stats_empty["mask_aligned"] is True


def _write_toy_processed(root, dataset: str, with_split: bool) -> None:
    samples = [
        ("img1", "train", "lung", 230),
        ("img2", "train", "kidney", 140),
        ("img3", "test", "brain", 150),
    ]
    meta_rows = []
    for image_id, subset, organ, rgb_val in samples:
        paths = processed_paths(root, dataset, image_id)
        img = np.full((32, 32, 3), rgb_val, dtype=np.uint8)
        inst = np.zeros((32, 32), dtype=np.uint16)
        inst[2:12, 2:12] = 1
        inst[16:20, 16:20] = 2  # 16 px -> tiny
        sem3 = instance_to_sem3(inst, boundary_width=1)
        write_rgb(paths["images"], img)
        write_instance_mask(paths["inst_masks"], inst)
        write_label_u8(paths["sem3_masks"], sem3)
        meta_rows.append(
            {
                "id": image_id,
                "subset": subset,
                "organ": organ,
                "height": 32,
                "width": 32,
                "n_nuclei": 2,
                "fg_ratio": round(float(np.mean(inst > 0)), 6),
            }
        )

    meta_path = root / "processed" / dataset / "meta.csv"
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "subset", "organ", "height", "width", "n_nuclei", "fg_ratio"]
        )
        writer.writeheader()
        writer.writerows(meta_rows)

    if with_split:
        write_json(
            root / "splits" / f"{dataset}_split.json",
            {"train": ["img1"], "val": ["img2"], "test": ["img3"]},
        )


def test_dataset_report_with_and_without_split_json(tmp_path):
    _write_toy_processed(tmp_path, "monuseg", with_split=True)
    out_csv = tmp_path / "out" / "qc.csv"
    out_md = tmp_path / "out" / "qc.md"
    dataset_report(tmp_path, "monuseg", out_csv, out_md)

    with open(out_csv, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == QC_CSV_COLUMNS
        csv_rows = list(reader)

    assert len(csv_rows) == 3
    by_id = {r["id"]: r for r in csv_rows}
    assert by_id["img1"]["subset"] == "train"
    assert by_id["img2"]["subset"] == "val"
    assert by_id["img3"]["subset"] == "test"
    assert float(by_id["img1"]["white_ratio"]) == pytest.approx(1.0)

    md_text = out_md.read_text(encoding="utf-8")
    assert "## 1. Tổng hợp theo tập" in md_text
    assert "## 2. Tổng hợp theo cơ quan" in md_text
    assert "## 3. Kiểm tra vấn đề dữ liệu" in md_text
    assert "| val |" in md_text
    assert "lung" in md_text and "kidney" in md_text and "brain" in md_text
    assert "21,6%" in md_text

    # Without split JSON, fall back to meta.csv subsets
    (tmp_path / "splits" / "monuseg_split.json").unlink()
    out_csv_fb = tmp_path / "out" / "qc_fb.csv"
    out_md_fb = tmp_path / "out" / "qc_fb.md"
    dataset_report(tmp_path, "monuseg", out_csv_fb, out_md_fb)
    with open(out_csv_fb, encoding="utf-8", newline="") as f:
        fb_rows = {r["id"]: r for r in csv.DictReader(f)}
    assert fb_rows["img2"]["subset"] == "train"
