"""MoNuSeg 2018: XML polygon annotations -> masks in the common format.

OWNER: M1
STATUS: Implemented (M1-03..M1-05).

Raw layout expected:
    data/raw/monuseg/train/Tissue Images/*.tif   1000x1000 RGB
    data/raw/monuseg/train/Annotations/*.xml     Aperio XML, one <Region> per nucleus
    data/raw/monuseg/test/*.tif + *.xml          14 images (+ XML)

Output: data/processed/monuseg/{images,inst_masks,sem3_masks}/<id>.png + meta.csv
(``id`` = TCGA file stem, e.g. ``TCGA-18-5592-01Z-00-DX1``).

Acceptance checks (put numbers in docs/data_qc_report.md):
  * 37 train (30 original Kumar 2017 + 7 added) + 14 test images, all 1000x1000
  * ~24,100 nuclei in train (~21,600 in original 30), ~6,700-7,000 in test
  * foreground ratio on test ≈ 21.6 % (plan Mục 2) — big deviation = bug
  * overlay of polygons on image looks aligned (notebooks/01_data_exploration.ipynb)
"""

from __future__ import annotations

import csv
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from skimage.draw import polygon as draw_polygon

from nucseg.data.targets import instance_to_sem3
from nucseg.utils.io import read_rgb, write_instance_mask, write_label_u8, write_rgb

logger = logging.getLogger(__name__)

# TCGA tissue-source-site code -> organ (verified against GDC TCGA TSS tables & MoNuSeg).
# Used for organ-coverage of the train/val split and per-organ error analysis.
ORGAN_BY_TCGA_PREFIX: dict[str, str] = {
    # Lung (LUSC / LUAD)
    "TCGA-18": "lung",
    "TCGA-21": "lung",
    "TCGA-38": "lung",
    "TCGA-44": "lung",
    "TCGA-49": "lung",
    "TCGA-50": "lung",
    "TCGA-69": "lung",
    # Breast (BRCA)
    "TCGA-A7": "breast",
    "TCGA-AC": "breast",
    "TCGA-AO": "breast",
    "TCGA-AR": "breast",
    "TCGA-E2": "breast",
    # Kidney (KIRC / KIRP)
    "TCGA-2Z": "kidney",
    "TCGA-B0": "kidney",
    "TCGA-F9": "kidney",
    "TCGA-GL": "kidney",
    "TCGA-HE": "kidney",
    "TCGA-IZ": "kidney",
    "TCGA-MH": "kidney",
    "TCGA-UZ": "kidney",
    # Prostate (PRAD)
    "TCGA-CH": "prostate",
    "TCGA-EJ": "prostate",
    "TCGA-G9": "prostate",
    "TCGA-HC": "prostate",
    # Bladder (BLCA)
    "TCGA-CU": "bladder",
    "TCGA-DK": "bladder",
    "TCGA-G2": "bladder",
    "TCGA-ZF": "bladder",
    # Colon (COAD)
    "TCGA-A6": "colon",
    "TCGA-AY": "colon",
    "TCGA-NH": "colon",
    # Stomach (STAD)
    "TCGA-KB": "stomach",
    "TCGA-RD": "stomach",
    # Liver (LIHC)
    "TCGA-BC": "liver",
    # Brain (LGG)
    "TCGA-FG": "brain",
    "TCGA-HT": "brain",
    # Cervix (CESC)
    "TCGA-XS": "cervix",
}

META_COLUMNS = ["id", "subset", "organ", "height", "width", "n_nuclei", "fg_ratio"]


def parse_xml_polygons(xml_path: str | Path) -> list[np.ndarray]:
    """Return one ``(K, 2)`` float64 array of ``(x, y)`` vertices per annotated nucleus.

    Reads Aperio XML annotations under ``Annotation/Regions/Region/Vertices/Vertex``.
    Regions with fewer than 3 vertices are skipped and logged.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    polygons: list[np.ndarray] = []
    skipped = 0

    for region in root.findall(".//Region"):
        vertices = region.findall("./Vertices/Vertex")
        if len(vertices) < 3:
            skipped += 1
            continue
        coords = np.array(
            [[float(v.attrib["X"]), float(v.attrib["Y"])] for v in vertices],
            dtype=np.float64,
        )
        polygons.append(coords)

    if skipped > 0:
        logger.warning("Skipped %d degenerate region(s) (< 3 vertices) in %s", skipped, xml_path)
    return polygons


def _rasterize_polygons(
    polygons: list[np.ndarray], shape: tuple[int, int]
) -> tuple[np.ndarray, int]:
    """Rasterize polygons into a uint16 instance map and return ``(inst, overlap_pixels)``.

    Overlap policy (later-polygon-wins): polygons are drawn in XML order; if two
    polygons overlap, later nucleus IDs overwrite earlier ones at the shared
    pixels and the overwritten pixel count is accumulated for QC reporting.
    """
    max_u16 = np.iinfo(np.uint16).max
    if len(polygons) > max_u16:
        raise ValueError(f"Too many polygons ({len(polygons)}) for uint16 instance map")

    inst = np.zeros(shape, dtype=np.uint16)
    overlap_pixels = 0
    next_id = 1

    for pts in polygons:
        pts_arr = np.asarray(pts, dtype=np.float64)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or pts_arr.shape[0] < 3:
            continue
        # XML vertices are (x, y); skimage.draw.polygon expects (row=y, col=x).
        rr, cc = draw_polygon(pts_arr[:, 1], pts_arr[:, 0], shape=shape)
        if rr.size == 0:
            continue
        overlap_pixels += int(np.count_nonzero(inst[rr, cc] > 0))
        inst[rr, cc] = next_id
        next_id += 1

    if overlap_pixels > 0:
        logger.info(
            "Rasterized %d nuclei with %d overlapping pixel(s) (later-polygon-wins)",
            next_id - 1,
            overlap_pixels,
        )
    return inst, overlap_pixels


def polygons_to_instance_mask(polygons: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Rasterise polygons into a uint16 instance map (0 = background, i = i-th nucleus).

    Overlapping polygons follow the later-polygon-wins rule (polygons drawn in
    input order overwrite earlier pixels and overlaps are logged for QC).
    """
    inst, _ = _rasterize_polygons(polygons, shape)
    return inst


def organ_of(image_id: str) -> str:
    """Map an image id to its organ via ``ORGAN_BY_TCGA_PREFIX`` ('unknown' if absent)."""
    prefix = "-".join(image_id.split("-")[:2])
    return ORGAN_BY_TCGA_PREFIX.get(prefix, "unknown")


def _collect_monuseg_pairs(raw_dir: Path) -> list[tuple[str, Path, Path]]:
    """Collect sorted ``(subset, tif_path, xml_path)`` pairs for MoNuSeg train and test."""
    layout = [
        ("train", raw_dir / "train" / "Tissue Images", raw_dir / "train" / "Annotations"),
        ("test", raw_dir / "test", raw_dir / "test"),
    ]
    pairs: list[tuple[str, Path, Path]] = []
    for subset, img_dir, xml_dir in layout:
        tifs = sorted(img_dir.glob("*.tif"))
        if not tifs:
            raise FileNotFoundError(f"No .tif images found for subset {subset!r} in {img_dir}")
        for tif_path in tifs:
            xml_path = xml_dir / f"{tif_path.stem}.xml"
            if not xml_path.is_file():
                raise FileNotFoundError(f"Missing XML annotation for {tif_path}: {xml_path}")
            pairs.append((subset, tif_path, xml_path))
    return pairs


def convert_monuseg(
    raw_dir: str | Path = "data/raw/monuseg",
    out_dir: str | Path = "data/processed/monuseg",
    boundary_width: int = 2,
) -> None:
    """Convert every train + test image; write images, inst/sem3 masks and meta.csv.

    meta.csv columns: id, subset (train|test), organ, height, width, n_nuclei, fg_ratio
    """
    raw_root = Path(raw_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pairs = _collect_monuseg_pairs(raw_root)
    rows: list[dict[str, object]] = []
    total_overlap = 0

    for subset, tif_path, xml_path in pairs:
        image_id = tif_path.stem
        img = read_rgb(tif_path)
        height, width = img.shape[:2]

        polygons = parse_xml_polygons(xml_path)
        inst, overlap_px = _rasterize_polygons(polygons, (height, width))
        total_overlap += overlap_px
        sem3 = instance_to_sem3(inst, boundary_width=boundary_width)

        write_rgb(out_root / "images" / f"{image_id}.png", img)
        write_instance_mask(out_root / "inst_masks" / f"{image_id}.png", inst)
        write_label_u8(out_root / "sem3_masks" / f"{image_id}.png", sem3)

        fg_mask = inst > 0
        n_nuclei = int(np.unique(inst[fg_mask]).size)
        fg_ratio = round(float(np.mean(fg_mask)), 6)
        rows.append(
            {
                "id": image_id,
                "subset": subset,
                "organ": organ_of(image_id),
                "height": height,
                "width": width,
                "n_nuclei": n_nuclei,
                "fg_ratio": fg_ratio,
            }
        )

    meta_path = out_root / "meta.csv"
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    for subset in ("train", "test"):
        sub_rows = [r for r in rows if r["subset"] == subset]
        n_imgs = len(sub_rows)
        tot_nuc = sum(int(r["n_nuclei"]) for r in sub_rows)
        mean_fg = sum(float(r["fg_ratio"]) for r in sub_rows) / max(n_imgs, 1)
        logger.info(
            "Converted MoNuSeg %s: %d images, %d nuclei, mean fg_ratio=%.4f",
            subset,
            n_imgs,
            tot_nuc,
            mean_fg,
        )
    logger.info("Total overlapping pixels across MoNuSeg: %d", total_overlap)
