"""Full-image evaluation (validation during training, final test, TNBC).

OWNER: M2 (metrics loop); uses M1's tiling and M4's watershed.
STATUS: TODO

M3-05 and M2-08 implement tiled prediction and evaluation below.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from nucseg.data.tiling import sliding_window_predict
from nucseg.metrics import aggregated_jaccard_index, dice_score, iou_score, panoptic_quality
from nucseg.postprocess.watershed import binary_connected_components, probs_to_instances
from nucseg.utils.io import write_instance_mask, write_label_u8
from nucseg.utils.notimpl import todo

if TYPE_CHECKING:
    from torch import Tensor

    from nucseg.utils.config import Config


def predict_full_image(model, image, cfg):
    """(3, H, W) tensor -> (3, H, W) softmax probabilities via
    nucseg.data.tiling.sliding_window_predict with cfg.inference.{tile_size, overlap, blend}.
    Optional test-time augmentation (flips) controlled by cfg.inference.tta. TODO(M2)."""

    # The caller puts the model in evaluation mode and places the image on its device.
    # When enabled, flip augmentation averages each tile's four aligned predictions.
    inference = cfg.inference
    flips = ((-1,), (-2,), (-2, -1)) if inference.get("tta", False) else ()

    def predict_tiles(tiles: Tensor) -> Tensor:
        probabilities = model(tiles).softmax(dim=1)
        for dims in flips:
            flipped = model(tiles.flip(dims)).softmax(dim=1)
            probabilities += flipped.flip(dims)
        return probabilities / (1 + len(flips)) if flips else probabilities

    return sliding_window_predict(
        predict_tiles,
        image,
        tile=inference.tile_size,
        overlap=inference.overlap,
        blend=inference.blend,
    )

    raise todo("M2", "predict_full_image")


def _organ_lookup(dataset, cfg: Config) -> dict[str, str]:
    root = getattr(dataset, "root", cfg.paths.data_root)
    name = getattr(dataset, "dataset", cfg.data.dataset)
    path = Path(root) / "processed" / name / "meta.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["id"]: row.get("organ", "") for row in csv.DictReader(stream)}


def _instance_prediction(probs: np.ndarray, ignore: np.ndarray, options: Config) -> np.ndarray:
    # Exclude ignored pixels before labelling so they cannot connect separate nuclei.
    valid_probs = probs.copy()
    valid_probs[:, ignore] = 0
    if options.method == "cc":
        return binary_connected_components(valid_probs, options.fg_threshold, options.min_size)
    if options.method == "watershed":
        return probs_to_instances(
            valid_probs,
            fg_threshold=options.fg_threshold,
            marker_threshold=options.marker_threshold,
            min_marker_size=options.min_marker_size,
            min_size=options.min_size,
        )
    raise ValueError(f"Unknown postprocess method: {options.method}")


def evaluate(model, dataset, cfg, save_dir=None, instance: bool = False) -> dict:
    """Loop over a FullImageDataset and return

        {"dice": mean, "iou": mean, ["aji", "pq", "dq", "sq"],
         "per_image": [{"id", "organ", "dice", "iou", ...}, ...]}

    ``per_image`` feeds the per-organ error analysis (plan Mục 5, whole team).
    If ``instance``: apply post-processing (cfg.postprocess.method: "watershed" | "cc").
    If ``save_dir``: save probability maps / masks for visualisation (M4). TODO(M2)."""
    import torch

    organs = _organ_lookup(dataset, cfg)
    output = Path(save_dir) if save_dir is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)

    metrics = ["dice", "iou"]
    if instance:
        metrics.extend(["aji", "pq", "dq", "sq"])
    rows = []
    was_training = model.training
    reference = next(model.parameters(), None)
    if reference is None:
        reference = next(model.buffers(), None)
    model.eval()
    try:
        with torch.no_grad():
            for sample in dataset:
                image_id = sample["id"]
                image = sample["image"]
                if reference is not None:
                    image = image.to(reference.device)
                probs = predict_full_image(model, image, cfg).cpu().numpy()
                labels = probs.argmax(axis=0)
                pred = labels > 0
                target = sample["mask"].cpu().numpy() > 0
                ignore = sample["ignore"].cpu().numpy().astype(bool, copy=False)
                row = {
                    "id": image_id,
                    "organ": sample.get("organ") or organs.get(image_id) or "unknown",
                    "dice": dice_score(pred, target, ignore),
                    "iou": iou_score(pred, target, ignore),
                }
                if instance:
                    predicted = _instance_prediction(probs, ignore, cfg.postprocess)
                    truth = np.where(ignore, 0, sample["inst"].cpu().numpy())
                    row["aji"] = aggregated_jaccard_index(predicted, truth)
                    quality = panoptic_quality(predicted, truth)
                    for key in ("pq", "dq", "sq"):
                        row[key] = quality[key]

                if output is not None:
                    np.save(output / f"{image_id}_probs.npy", probs)
                    write_label_u8(output / f"{image_id}_sem3.png", labels)
                    if instance:
                        write_instance_mask(output / f"{image_id}_inst.png", predicted)
                rows.append(row)
    finally:
        model.train(was_training)

    if not rows:
        raise ValueError("Cannot evaluate an empty dataset")
    means = {key: sum(row[key] for row in rows) / len(rows) for key in metrics}
    return {**means, "per_image": rows}

    raise todo("M2", "evaluate")
