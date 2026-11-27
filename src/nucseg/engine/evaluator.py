"""Full-image evaluation (validation during training, final test, TNBC).

OWNER: M2 (metrics loop); uses M1's tiling and M4's watershed.
STATUS: TODO
"""

from __future__ import annotations

from nucseg.utils.notimpl import todo


def predict_full_image(model, image, cfg):
    """(3, H, W) tensor -> (3, H, W) softmax probabilities via
    nucseg.data.tiling.sliding_window_predict with cfg.inference.{tile_size, overlap, blend}.
    Optional test-time augmentation (flips) controlled by cfg.inference.tta. TODO(M2)."""
    raise todo("M2", "predict_full_image")


def evaluate(model, dataset, cfg, save_dir=None, instance: bool = False) -> dict:
    """Loop over a FullImageDataset and return

        {"dice": mean, "iou": mean, ["aji", "pq", "dq", "sq"],
         "per_image": [{"id", "organ", "dice", "iou", ...}, ...]}

    ``per_image`` feeds the per-organ error analysis (plan Mục 5, whole team).
    If ``instance``: apply post-processing (cfg.postprocess.method: "watershed" | "cc").
    If ``save_dir``: save probability maps / masks for visualisation (M4). TODO(M2)."""
    raise todo("M2", "evaluate")
