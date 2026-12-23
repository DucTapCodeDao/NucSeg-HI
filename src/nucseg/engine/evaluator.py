"""Full-image evaluation (validation during training, final test, TNBC).

OWNER: M2 (metrics loop); uses M3's tiling and M4's watershed / AJI / PQ.
STATUS: implemented (pixel metrics + per-image table). Instance metrics need M4's
PR; tiling falls back to padding the whole image until M3's tiling is merged.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nucseg.metrics.pixel import dice_score, iou_score

_PAD_MULTIPLE = 32  # the encoder halves H and W (depth-1) times


def _pad_to_multiple(
    x: torch.Tensor, multiple: int = _PAD_MULTIPLE
) -> tuple[torch.Tensor, int, int]:
    """Pad (B, C, H, W) on the bottom/right so H and W are multiples of ``multiple``."""
    h, w = x.shape[-2:]
    pad_h, pad_w = (-h) % multiple, (-w) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, 0, 0
    mode = "reflect" if pad_h < h and pad_w < w else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=mode), pad_h, pad_w


def _softmax_forward(model, x: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) -> softmax probabilities of the same size (pads internally)."""
    x, pad_h, pad_w = _pad_to_multiple(x)
    probs = model(x).softmax(1)
    h, w = probs.shape[-2:]
    return probs[..., : h - pad_h, : w - pad_w]


def _tta_forward(model, x: torch.Tensor, tta: bool) -> torch.Tensor:
    """Average the probabilities over flips when ``tta`` (identity only otherwise)."""
    probs = _softmax_forward(model, x)
    if not tta:
        return probs
    for dims in ((3,), (2,), (2, 3)):
        probs = probs + _softmax_forward(model, x.flip(dims)).flip(dims)
    return probs / 4.0


def predict_full_image(model, image, cfg):
    """(3, H, W) tensor -> (3, H, W) softmax probabilities via
    nucseg.data.tiling.sliding_window_predict with cfg.inference.{tile_size, overlap, blend}.
    Optional test-time augmentation (flips) controlled by cfg.inference.tta.

    Until M3's tiling is implemented the whole image is padded to a multiple of 32
    and fed to the model in one pass.
    """
    from nucseg.data.tiling import sliding_window_predict
    from nucseg.utils.notimpl import NotImplementedYet

    inf = cfg.inference
    device = next(model.parameters()).device
    tta = bool(inf.get("tta", False))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            image = image.to(device)

            def predict_fn(batch: torch.Tensor) -> torch.Tensor:
                return _tta_forward(model, batch, tta)

            try:
                probs = sliding_window_predict(
                    predict_fn,
                    image,
                    tile=inf.tile_size,
                    overlap=inf.overlap,
                    blend=inf.blend,
                )
            except NotImplementedYet:
                probs = predict_fn(image.unsqueeze(0))[0]
    finally:
        model.train(was_training)
    return probs


def _load_organs(dataset) -> dict[str, str]:
    """id -> organ from processed/<dataset>/meta.csv (empty dict if unavailable)."""
    root, name = getattr(dataset, "root", None), getattr(dataset, "dataset", None)
    if root is None or name is None:
        return {}
    path = Path(root) / "processed" / name / "meta.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["id"]: row.get("organ", "unknown") for row in csv.DictReader(f)}


def _instances(probs: np.ndarray, cfg) -> np.ndarray:
    """(3, H, W) probabilities -> instance map using cfg.postprocess.method."""
    from nucseg.postprocess.watershed import binary_connected_components, probs_to_instances

    pp = cfg.postprocess
    if pp.method == "watershed":
        return probs_to_instances(
            probs,
            fg_threshold=pp.fg_threshold,
            marker_threshold=pp.marker_threshold,
            min_marker_size=pp.min_marker_size,
            min_size=pp.min_size,
        )
    return binary_connected_components(probs, fg_threshold=pp.fg_threshold, min_size=pp.min_size)


def evaluate(model, dataset, cfg, save_dir=None, instance: bool = False) -> dict:
    """Loop over a FullImageDataset and return

        {"dice": mean, "iou": mean, ["aji", "pq", "dq", "sq"],
         "per_image": [{"id", "organ", "dice", "iou", ...}, ...]}

    ``per_image`` feeds the per-organ error analysis (plan Mục 5, whole team).
    If ``instance``: apply post-processing (cfg.postprocess.method: "watershed" | "cc").
    If ``save_dir``: save probability maps / masks for visualisation (M4).

    Dice / IoU are computed per image and then averaged (macro average).
    """
    if instance:
        from nucseg.metrics.instance import aggregated_jaccard_index, panoptic_quality

    organs = _load_organs(dataset)
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    per_image: list[dict] = []
    for i in range(len(dataset)):
        item = dataset[i]
        image_id = str(item["id"])
        probs = predict_full_image(model, item["image"], cfg).float().cpu()
        pred = probs.argmax(0).numpy() > 0
        gt = item["mask"].numpy() > 0
        ignore = item["ignore"].numpy()

        rec = {
            "id": image_id,
            "organ": organs.get(image_id, "unknown"),
            "dice": dice_score(pred, gt, ignore),
            "iou": iou_score(pred, gt, ignore),
        }
        probs_np = probs.numpy()
        if instance:
            pred_inst = _instances(probs_np, cfg)
            gt_inst = item["inst"].numpy()
            pq = panoptic_quality(pred_inst, gt_inst)
            rec.update(
                aji=aggregated_jaccard_index(pred_inst, gt_inst),
                pq=pq["pq"],
                dq=pq["dq"],
                sq=pq["sq"],
            )
            if save_dir is not None:
                np.save(save_dir / f"{image_id}_inst.npy", pred_inst.astype(np.int32))
        if save_dir is not None:
            np.save(save_dir / f"{image_id}_probs.npy", probs_np.astype(np.float16))
        per_image.append(rec)

    result: dict = {}
    for key in ("dice", "iou", "aji", "pq", "dq", "sq"):
        if per_image and key in per_image[0]:
            result[key] = float(np.mean([r[key] for r in per_image]))
    result["per_image"] = per_image
    return result
