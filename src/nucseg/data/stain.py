"""Macenko stain normalisation (optional experiment: with / without — plan Mục 4.2, 4.3).

OWNER: M5
STATUS: TODO

RULE: the reference stain matrix is fitted on TRAIN images only (never val/test,
plan Mục 3C). Save it to outputs/<exp>/stain_reference.npz so inference reuses it.
Library option: ``torchstain`` (MacenkoNormalizer) — cite it in the report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nucseg.utils.notimpl import todo


class MacenkoNormalizer:
    """fit(reference images) -> transform(image) -> image with reference staining."""

    def __init__(self, alpha: float = 1.0, beta: float = 0.15, io: int = 240) -> None:
        self.alpha, self.beta, self.io = alpha, beta, io
        self.stain_matrix: np.ndarray | None = None  # (3, 2)
        self.max_conc: np.ndarray | None = None       # (2,)

    def fit(self, images: list[np.ndarray]) -> MacenkoNormalizer:
        """TODO(M5): estimate stain matrix + max concentrations from train images."""
        raise todo("M5", "MacenkoNormalizer.fit")

    def transform(self, image: np.ndarray) -> np.ndarray:
        """TODO(M5): uint8 RGB in -> uint8 RGB out; robust to mostly-white tiles."""
        raise todo("M5", "MacenkoNormalizer.transform")

    def save(self, path: str | Path) -> None:
        np.savez(path, stain_matrix=self.stain_matrix, max_conc=self.max_conc,
                 params=np.array([self.alpha, self.beta, self.io]))

    @classmethod
    def load(cls, path: str | Path) -> MacenkoNormalizer:
        d = np.load(path)
        alpha, beta, io = d["params"].tolist()
        obj = cls(alpha=alpha, beta=beta, io=int(io))
        obj.stain_matrix, obj.max_conc = d["stain_matrix"], d["max_conc"]
        return obj


def build_stain_normalizer(method: str, train_images: list[np.ndarray] | None = None):
    """``method`` from config ``data.stain_norm``: 'none' -> None, 'macenko' -> fitted normaliser."""
    if method in (None, "none", False):
        return None
    if method == "macenko":
        if not train_images:
            raise ValueError("Macenko needs TRAIN images to fit the reference")
        return MacenkoNormalizer().fit(train_images)
    raise ValueError(f"Unknown stain_norm {method!r}")
