"""Unit tests for MoNuSeg XML parsing, rasterization, conversion, and 3-class targets."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nucseg.data.monuseg import (
    convert_monuseg,
    organ_of,
    parse_xml_polygons,
    polygons_to_instance_mask,
)
from nucseg.data.targets import BACKGROUND, BOUNDARY, INTERIOR, instance_to_sem3
from nucseg.utils.io import read_label, read_rgb

FIXTURE_XML = Path(__file__).parent / "fixtures" / "monuseg_mini.xml"


def test_parse_xml_polygons_skips_degenerate_and_preserves_xy(caplog):
    with caplog.at_level("WARNING"):
        polys = parse_xml_polygons(FIXTURE_XML)

    assert len(polys) == 3
    assert "Skipped 1 degenerate region" in caplog.text
    assert polys[0].shape == (4, 2)
    assert np.allclose(polys[0], [[4, 2], [16, 2], [16, 8], [4, 8]])


def test_polygons_to_instance_mask_xy_orientation_clipping_and_overlap():
    # Non-square rectangle: x in [4, 16], y in [2, 8] -> verifies (row=y, col=x)
    rect = np.array([[4.0, 2.0], [16.0, 2.0], [16.0, 8.0], [4.0, 8.0]])
    # Overlapping square: x in [12, 22], y in [5, 15] -> later polygon wins
    overlap = np.array([[12.0, 5.0], [22.0, 5.0], [22.0, 15.0], [12.0, 15.0]])
    # Slightly out-of-bounds polygon -> clipped cleanly to image bounds
    oob = np.array([[-2.0, -2.0], [3.0, -2.0], [3.0, 3.0], [-2.0, 3.0]])

    inst = polygons_to_instance_mask([rect, overlap, oob], shape=(24, 32))
    assert inst.dtype == np.uint16
    assert inst.shape == (24, 32)

    # Pure region of rect (row=4, col=6) -> id 1
    assert inst[4, 6] == 1
    # Transpose trap check: (row=10, col=4) must stay background (0), not id 1
    assert inst[10, 4] == 0
    # Overlap region (row=6, col=13) -> later polygon (id 2) wins
    assert inst[6, 13] == 2
    # Clipped out-of-bounds polygon at (row=0, col=0) -> id 3
    assert inst[0, 0] == 3


def test_organ_of_maps_train_and_test_prefixes():
    assert organ_of("TCGA-18-5592-01Z-00-DX1") == "lung"
    assert organ_of("TCGA-BC-A217-01Z-00-DX1") == "liver"
    assert organ_of("TCGA-FG-A4MU-01B-01-TS1") == "brain"
    assert organ_of("TCGA-XS-A8TJ-01Z-00-DX1") == "cervix"
    assert organ_of("TCGA-ZZ-0000-01A") == "unknown"


def test_convert_monuseg_end_to_end(tmp_path):
    raw_dir = tmp_path / "raw" / "monuseg"
    train_img_dir = raw_dir / "train" / "Tissue Images"
    train_xml_dir = raw_dir / "train" / "Annotations"
    test_dir = raw_dir / "test"
    train_img_dir.mkdir(parents=True)
    train_xml_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    train_id = "TCGA-18-5592-01Z-00-DX1"
    test_id = "TCGA-2Z-A9J9-01A-01-TS1"

    img = np.full((32, 32, 3), 180, dtype=np.uint8)
    Image.fromarray(img).save(train_img_dir / f"{train_id}.tif")
    Image.fromarray(img).save(test_dir / f"{test_id}.tif")
    shutil.copy(FIXTURE_XML, train_xml_dir / f"{train_id}.xml")
    shutil.copy(FIXTURE_XML, test_dir / f"{test_id}.xml")

    out_dir = tmp_path / "processed" / "monuseg"
    convert_monuseg(raw_dir=raw_dir, out_dir=out_dir, boundary_width=2)

    for subset_id in (train_id, test_id):
        saved_img = read_rgb(out_dir / "images" / f"{subset_id}.png")
        inst = read_label(out_dir / "inst_masks" / f"{subset_id}.png")
        sem3 = read_label(out_dir / "sem3_masks" / f"{subset_id}.png")
        assert saved_img.shape == (32, 32, 3)
        assert inst.shape == (32, 32)
        assert sem3.shape == (32, 32)
        assert np.array_equal(sem3 > 0, inst > 0)
        assert set(np.unique(sem3)) <= {BACKGROUND, INTERIOR, BOUNDARY}

    with open(out_dir / "meta.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    by_id = {r["id"]: r for r in rows}
    assert by_id[train_id]["subset"] == "train"
    assert by_id[train_id]["organ"] == "lung"
    assert by_id[test_id]["subset"] == "test"
    assert by_id[test_id]["organ"] == "kidney"
    assert by_id[train_id]["n_nuclei"] == "3"
    assert float(by_id[train_id]["fg_ratio"]) > 0.0


def test_instance_to_sem3_boundary_width_and_empty():
    empty = np.zeros((16, 16), dtype=np.uint16)
    sem_empty = instance_to_sem3(empty, boundary_width=2)
    assert sem_empty.dtype == np.uint8
    assert np.all(sem_empty == BACKGROUND)

    inst = np.zeros((32, 32), dtype=np.uint16)
    inst[6:26, 6:26] = 1
    sem_w2 = instance_to_sem3(inst, boundary_width=2)
    assert np.array_equal(sem_w2 > 0, inst > 0)
    assert np.any(sem_w2 == INTERIOR)
    assert np.any(sem_w2 == BOUNDARY)

    with pytest.raises(ValueError, match="boundary_width"):
        instance_to_sem3(inst, boundary_width=-1)
