"""MoNuSeg 2018: XML polygon annotations -> masks in the common format.

OWNER: M1
STATUS: TODO

Raw layout expected (adjust after downloading):
    data/raw/monuseg/train/Tissue Images/*.tif   1000x1000 RGB
    data/raw/monuseg/train/Annotations/*.xml     Aperio XML, one <Region> per nucleus
    data/raw/monuseg/test/...                    14 images (+ XML)

Output: data/processed/monuseg/{images,inst_masks,sem3_masks}/<id>.png + meta.csv
(``id`` = TCGA file stem, e.g. ``TCGA-18-5592-01Z-00-DX1``).

Acceptance checks (put numbers in docs/data_qc_report.md):
  * 30 train + 14 test images, all 1000x1000
  * ~21,600 nuclei in train, ~7,000 in test
  * foreground ratio on test ≈ 21.6 % (plan Mục 2) — big deviation = bug
  * overlay of polygons on image looks aligned (notebooks/01_data_exploration.ipynb)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nucseg.utils.notimpl import todo

# TCGA tissue-source-site code -> organ. Fill from the MoNuSeg paper / website.
# Used for organ-coverage of the train/val split and per-organ error analysis.
ORGAN_BY_TCGA_PREFIX: dict[str, str] = {
    # "TCGA-18": "lung", ...   TODO(M1)
}


def parse_xml_polygons(xml_path: str | Path) -> list[np.ndarray]:
    """Return one (K, 2) float array of (x, y) vertices per annotated nucleus.

    TODO(M1): use xml.etree.ElementTree; vertices are under
    ``Annotation/Regions/Region/Vertices/Vertex`` with attributes X, Y.
    Skip regions with < 3 vertices and log how many were skipped.
    """
    raise todo("M1", "parse_xml_polygons")


def polygons_to_instance_mask(polygons: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Rasterise polygons into a uint16 instance map (0 = background, i = i-th nucleus).

    TODO(M1): ``skimage.draw.polygon`` or ``cv2.fillPoly``. Decide and DOCUMENT how
    overlapping polygons are handled (e.g. later polygon wins) and count overlaps
    for the QC report.
    """
    raise todo("M1", "polygons_to_instance_mask")


def organ_of(image_id: str) -> str:
    """Map an image id to its organ via ``ORGAN_BY_TCGA_PREFIX`` ('unknown' if absent)."""
    prefix = "-".join(image_id.split("-")[:2])
    return ORGAN_BY_TCGA_PREFIX.get(prefix, "unknown")


def convert_monuseg(raw_dir: str | Path = "data/raw/monuseg",
                    out_dir: str | Path = "data/processed/monuseg",
                    boundary_width: int = 2) -> None:
    """Convert every train + test image; write images, inst/sem3 masks and meta.csv.

    meta.csv columns: id, subset (train|test), organ, height, width, n_nuclei, fg_ratio

    TODO(M1): loop images -> read_rgb -> parse_xml_polygons -> polygons_to_instance_mask
    -> nucseg.data.targets.instance_to_sem3 -> nucseg.utils.io writers.
    """
    raise todo("M1", "convert_monuseg")
