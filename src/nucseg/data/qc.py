"""Data quality-control statistics -> docs/data_qc_report.md (deliverable #2, plan Mục 8).

OWNER: M1 (M3 runs it for NuInsSeg)
STATUS: Implemented (M1-12).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from nucseg.data.targets import BOUNDARY
from nucseg.utils.io import processed_paths, read_json, read_label, read_rgb

QC_CSV_COLUMNS = [
    "id",
    "subset",
    "organ",
    "height",
    "width",
    "n_nuclei",
    "fg_ratio",
    "boundary_ratio",
    "mean_area",
    "median_area",
    "n_tiny",
    "n_touching",
    "ignored_ratio",
    "white_ratio",
    "mean_r",
    "mean_g",
    "mean_b",
    "mask_aligned",
]


def _nucleus_areas(inst_arr: np.ndarray) -> np.ndarray:
    fg = inst_arr[inst_arr > 0]
    if fg.size == 0:
        return np.empty(0, dtype=np.int64)
    _, counts = np.unique(fg, return_counts=True)
    return counts


def _count_touching_instances(inst_arr: np.ndarray) -> int:
    if inst_arr.ndim != 2 or inst_arr.shape[0] < 1 or inst_arr.shape[1] < 1:
        return 0
    parts: list[np.ndarray] = []
    if inst_arr.shape[1] > 1:
        a_h, b_h = inst_arr[:, :-1], inst_arr[:, 1:]
        touch_h = (a_h > 0) & (b_h > 0) & (a_h != b_h)
        if np.any(touch_h):
            parts.extend((a_h[touch_h], b_h[touch_h]))
    if inst_arr.shape[0] > 1:
        a_v, b_v = inst_arr[:-1, :], inst_arr[1:, :]
        touch_v = (a_v > 0) & (b_v > 0) & (a_v != b_v)
        if np.any(touch_v):
            parts.extend((a_v[touch_v], b_v[touch_v]))
    if not parts:
        return 0
    return int(np.unique(np.concatenate(parts)).size)


def image_stats(image_id: str, inst, sem3, ignore=None) -> dict[str, Any]:
    """Per-image numbers: n_nuclei, fg_ratio (nucleus pixels / all pixels),
    boundary_ratio, mean/median nucleus area (px), n_tiny (< 30 px), n_touching
    (instances sharing a 4-connected border), ignored_ratio, mask_aligned.
    """
    inst_arr = np.asarray(inst)
    sem3_arr = np.asarray(sem3)
    if inst_arr.shape != sem3_arr.shape:
        raise ValueError(
            f"inst shape {inst_arr.shape} != sem3 shape {sem3_arr.shape} for {image_id!r}"
        )

    if ignore is not None:
        ignore_arr = np.asarray(ignore)
        if ignore_arr.shape != inst_arr.shape:
            raise ValueError(
                f"ignore shape {ignore_arr.shape} != inst shape {inst_arr.shape} for {image_id!r}"
            )
        ignored_ratio = float(np.mean(ignore_arr > 0)) if inst_arr.size > 0 else 0.0
    else:
        ignored_ratio = 0.0

    areas = _nucleus_areas(inst_arr)
    n_nuclei = int(areas.size)
    if inst_arr.size == 0:
        fg_ratio = 0.0
        boundary_ratio = 0.0
    else:
        fg_ratio = float(np.mean(inst_arr > 0))
        boundary_ratio = float(np.mean(sem3_arr == BOUNDARY))

    mean_area = float(areas.mean()) if n_nuclei > 0 else 0.0
    median_area = float(np.median(areas)) if n_nuclei > 0 else 0.0
    n_tiny = int(np.sum(areas < 30)) if n_nuclei > 0 else 0
    n_touching = _count_touching_instances(inst_arr)
    mask_aligned = bool(np.array_equal(sem3_arr > 0, inst_arr > 0))

    return {
        "id": image_id,
        "n_nuclei": n_nuclei,
        "fg_ratio": fg_ratio,
        "boundary_ratio": boundary_ratio,
        "mean_area": mean_area,
        "median_area": median_area,
        "n_tiny": n_tiny,
        "n_touching": n_touching,
        "ignored_ratio": ignored_ratio,
        "mask_aligned": mask_aligned,
    }


def _load_subset_map(root: Path, dataset: str) -> dict[str, str]:
    split_file = root / "splits" / f"{dataset}_split.json"
    if not split_file.is_file():
        return {}
    data = read_json(split_file)
    mapping: dict[str, str] = {}
    for subset in ("train", "val", "test"):
        for image_id in data.get(subset, ()):
            mapping[str(image_id)] = subset
    return mapping


def _format_subset_row(
    label: str, items: list[dict[str, Any]], areas_list: list[np.ndarray]
) -> str:
    n_imgs = len(items)
    tot_nuc = sum(int(r["n_nuclei"]) for r in items)
    mean_fg = 100.0 * sum(float(r["fg_ratio"]) for r in items) / max(n_imgs, 1)
    mean_bd = 100.0 * sum(float(r["boundary_ratio"]) for r in items) / max(n_imgs, 1)
    all_areas = np.concatenate(areas_list) if areas_list else np.empty(0, dtype=np.int64)
    mean_area = float(all_areas.mean()) if all_areas.size > 0 else 0.0
    median_area = float(np.median(all_areas)) if all_areas.size > 0 else 0.0
    tot_tiny = sum(int(r["n_tiny"]) for r in items)
    tot_touch = sum(int(r["n_touching"]) for r in items)
    mean_white = 100.0 * sum(float(r["white_ratio"]) for r in items) / max(n_imgs, 1)
    return (
        f"| {label} | {n_imgs} | {tot_nuc:,} | {mean_fg:.2f}% | {mean_bd:.2f}% | "
        f"{mean_area:.1f} | {median_area:.1f} | {tot_tiny:,} | {tot_touch:,} | {mean_white:.2f}% |"
    )


def dataset_report(root: str | Path, dataset: str, out_csv: str | Path, out_md: str | Path) -> None:
    """Compute ``image_stats`` for every image, aggregate per subset and per organ,
    and write a CSV + a Markdown summary (tables only; figures go to results/figures/).

    Must report (plan Mục 8.2): number of images, number of nuclei, foreground
    ratio (train vs test — compare with 21.6 % for MoNuSeg test), detected problems
    (empty masks, misaligned polygons, overlaps, unknown organ).
    """
    root_path = Path(root)
    meta_path = root_path / "processed" / dataset / "meta.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    with open(meta_path, encoding="utf-8", newline="") as f:
        meta_rows = list(csv.DictReader(f))
    if not meta_rows:
        raise ValueError(f"Empty metadata file: {meta_path}")

    subset_override = _load_subset_map(root_path, dataset)
    rows: list[dict[str, Any]] = []
    areas_by_id: dict[str, np.ndarray] = {}

    for meta in meta_rows:
        image_id = meta["id"]
        subset = subset_override.get(image_id, meta.get("subset", "unknown"))
        organ = meta.get("organ", "unknown")
        paths = processed_paths(root_path, dataset, image_id)

        img = read_rgb(paths["images"])
        inst = np.asarray(read_label(paths["inst_masks"]))
        sem3 = np.asarray(read_label(paths["sem3_masks"]))
        ignore = (
            np.asarray(read_label(paths["ignore_masks"])) > 0
            if paths["ignore_masks"].is_file()
            else None
        )

        areas_by_id[image_id] = _nucleus_areas(inst)
        stats = image_stats(image_id, inst, sem3, ignore=ignore)
        white_ratio = float(np.mean(np.all(img > 220, axis=-1)))
        mean_r, mean_g, mean_b = (float(img[..., c].mean()) for c in range(3))

        rows.append(
            {
                "id": image_id,
                "subset": subset,
                "organ": organ,
                "height": int(meta.get("height", img.shape[0])),
                "width": int(meta.get("width", img.shape[1])),
                "n_nuclei": stats["n_nuclei"],
                "fg_ratio": round(stats["fg_ratio"], 6),
                "boundary_ratio": round(stats["boundary_ratio"], 6),
                "mean_area": round(stats["mean_area"], 2),
                "median_area": round(stats["median_area"], 2),
                "n_tiny": stats["n_tiny"],
                "n_touching": stats["n_touching"],
                "ignored_ratio": round(stats["ignored_ratio"], 6),
                "white_ratio": round(white_ratio, 6),
                "mean_r": round(mean_r, 2),
                "mean_g": round(mean_g, 2),
                "mean_b": round(mean_b, 2),
                "mask_aligned": stats["mask_aligned"],
            }
        )

    csv_path = Path(out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QC_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_organ: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_subset[row["subset"]].append(row)
        by_organ[row["organ"]].append(row)

    ordered_subsets = [s for s in ("train", "val", "test") if s in by_subset]
    ordered_subsets.extend(sorted(s for s in by_subset if s not in {"train", "val", "test"}))

    lines: list[str] = [
        f"# Báo cáo kiểm tra dữ liệu — `{dataset}`",
        "",
        f"- Tổng số ảnh: **{len(rows)}** | Tổng số nhân: **{sum(r['n_nuclei'] for r in rows):,}**",
        f"- File số liệu chi tiết từng ảnh: `{csv_path.as_posix()}`",
        "",
        "## 1. Tổng hợp theo tập",
        "",
        "| Tập | Số ảnh | Tổng nhân | FG ratio TB | Boundary ratio TB | DT nhân TB (px) | Trung vị DT (px) | Nhân < 30 px | Nhân chạm nhau | Vùng trắng TB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sub in ordered_subsets:
        items = by_subset[sub]
        areas = [areas_by_id[r["id"]] for r in items if areas_by_id[r["id"]].size > 0]
        lines.append(_format_subset_row(sub, items, areas))
    all_areas = [areas_by_id[r["id"]] for r in rows if areas_by_id[r["id"]].size > 0]
    lines.append(_format_subset_row("all", rows, all_areas))

    lines.extend(
        [
            "",
            "## 2. Tổng hợp theo cơ quan",
            "",
            "| Cơ quan | Train | Val | Test | Tổng ảnh | Tổng nhân | FG ratio TB | DT nhân TB (px) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for organ in sorted(by_organ):
        items = by_organ[organ]
        n_tr = sum(1 for r in items if r["subset"] == "train")
        n_va = sum(1 for r in items if r["subset"] == "val")
        n_te = sum(1 for r in items if r["subset"] == "test")
        tot_nuc = sum(int(r["n_nuclei"]) for r in items)
        mean_fg = 100.0 * sum(float(r["fg_ratio"]) for r in items) / max(len(items), 1)
        org_areas = [areas_by_id[r["id"]] for r in items if areas_by_id[r["id"]].size > 0]
        concat_areas = np.concatenate(org_areas) if org_areas else np.empty(0, dtype=np.int64)
        mean_area = float(concat_areas.mean()) if concat_areas.size > 0 else 0.0
        lines.append(
            f"| {organ} | {n_tr} | {n_va} | {n_te} | {len(items)} | "
            f"{tot_nuc:,} | {mean_fg:.2f}% | {mean_area:.1f} |"
        )

    empty_ids = [r["id"] for r in rows if int(r["n_nuclei"]) == 0]
    unknown_ids = [r["id"] for r in rows if r["organ"] == "unknown"]
    misaligned_ids = [r["id"] for r in rows if not r["mask_aligned"]]
    white_imgs = sorted(
        (r for r in rows if float(r["white_ratio"]) > 0.25),
        key=lambda r: float(r["white_ratio"]),
        reverse=True,
    )
    tot_nuc_all = sum(int(r["n_nuclei"]) for r in rows)
    tot_tiny_all = sum(int(r["n_tiny"]) for r in rows)
    tot_touch_all = sum(int(r["n_touching"]) for r in rows)
    r_vals = np.array([float(r["mean_r"]) for r in rows])
    g_vals = np.array([float(r["mean_g"]) for r in rows])
    b_vals = np.array([float(r["mean_b"]) for r in rows])

    lines.extend(["", "## 3. Kiểm tra vấn đề dữ liệu (QC checks)", ""])
    lines.append(
        f"- **Mặt nạ rỗng (`n_nuclei == 0`):** {len(empty_ids)} ảnh"
        + (f" ({', '.join(empty_ids)})" if empty_ids else "")
    )
    lines.append(
        f"- **Thiếu nhãn cơ quan (`unknown`):** {len(unknown_ids)} ảnh"
        + (f" ({', '.join(unknown_ids)})" if unknown_ids else "")
    )
    lines.append(
        f"- **Lệch giữa `inst_masks` và `sem3_masks`:** {len(misaligned_ids)} ảnh"
        + (f" ({', '.join(misaligned_ids)})" if misaligned_ids else "")
    )
    if white_imgs:
        top_white = ", ".join(
            f"`{r['id']}` ({100.0 * float(r['white_ratio']):.1f}%)" for r in white_imgs[:5]
        )
        lines.append(
            f"- **Ảnh có vùng trắng lớn (`white_ratio > 25%`):** {len(white_imgs)} ảnh — cao nhất: {top_white}"
        )
    else:
        lines.append("- **Ảnh có vùng trắng lớn (`white_ratio > 25%`):** 0 ảnh")

    tiny_pct = 100.0 * tot_tiny_all / max(tot_nuc_all, 1)
    touch_pct = 100.0 * tot_touch_all / max(tot_nuc_all, 1)
    lines.append(
        f"- **Nhân rất nhỏ (< 30 px):** {tot_tiny_all:,}/{tot_nuc_all:,} ({tiny_pct:.2f}%)"
    )
    lines.append(
        f"- **Nhân chạm nhau (4-connected):** {tot_touch_all:,}/{tot_nuc_all:,} ({touch_pct:.2f}%)"
    )
    lines.append(
        "- **Biến thiên màu nhuộm RGB trung bình trên mỗi ảnh:** "
        f"R ∈ [{r_vals.min():.1f}, {r_vals.max():.1f}] (std={r_vals.std():.1f}), "
        f"G ∈ [{g_vals.min():.1f}, {g_vals.max():.1f}] (std={g_vals.std():.1f}), "
        f"B ∈ [{b_vals.min():.1f}, {b_vals.max():.1f}] (std={b_vals.std():.1f})"
    )

    if dataset == "monuseg" and "test" in by_subset:
        test_fg = (
            100.0 * sum(float(r["fg_ratio"]) for r in by_subset["test"]) / len(by_subset["test"])
        )
        lines.append(
            f"- **Đối chiếu MoNuSeg test foreground:** đạt **{test_fg:.2f}%** "
            "(mốc tham chiếu kế hoạch: **≈ 21,6%**)."
        )

    md_path = Path(out_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
