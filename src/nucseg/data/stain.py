"""Macenko stain normalisation (optional experiment: with / without — plan Mục 4.2, 4.3).

OWNER: M5
STATUS: implemented (M5-09 code); the ``best_macenko.yaml`` runs are still to be done.

RULE: the reference stain matrix is fitted on TRAIN images only (never val/test,
plan Mục 3C). Save it to outputs/<exp>/stain_reference.npz so inference reuses it.

Method (Macenko et al., "A method for normalizing histology slides for
quantitative analysis", ISBI 2009), own numpy implementation:
  1. optical density OD = -log((I + 1) / io); drop near-white pixels (any OD < beta)
  2. project the tissue OD on the plane of its 2 largest principal directions
  3. the ``alpha`` and ``100 - alpha`` percentiles of the angle in that plane give
     the two stain vectors (haematoxylin first, eosin second)
  4. concentrations = least squares of OD on the stain vectors; the 99th percentile
     of each stain is matched to the reference, then the image is rebuilt with the
     reference stain vectors
The reference is the element-wise MEDIAN over the per-image estimates of all train
images, so it does not depend on one hand-picked "target" slide.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Fewer tissue pixels than this -> the stain estimate is not reliable.
MIN_TISSUE_PIXELS = 500
# Stain vectors closer than this (cosine) -> only one stain visible, ill-posed separation.
MAX_STAIN_COSINE = 0.995


class MacenkoNormalizer:
    """fit(reference images) -> transform(image) -> image with reference staining."""

    def __init__(self, alpha: float = 1.0, beta: float = 0.15, io: int = 240) -> None:
        self.alpha, self.beta, self.io = alpha, beta, io
        self.stain_matrix: np.ndarray | None = None  # (3, 2), columns = H, E (unit vectors)
        self.max_conc: np.ndarray | None = None  # (2,)

    def _optical_density(self, image: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 -> (H * W, 3) float32 optical density."""
        lut = -np.log((np.arange(256, dtype=np.float32) + 1.0) / self.io)
        return lut[image].reshape(-1, 3)

    def _estimate(self, od: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """OD -> (stain matrix (3, 2), concentrations (2, N), max concentrations (2,)).

        Returns None when the stains cannot be estimated (mostly-white or one-colour tile).
        """
        tissue = od[(od >= self.beta).all(axis=1)]
        if len(tissue) < MIN_TISSUE_PIXELS:
            return None
        _, vectors = np.linalg.eigh(np.cov(tissue, rowvar=False))  # ascending eigenvalues
        plane = vectors[:, [2, 1]]
        if (tissue @ plane[:, 0]).mean() < 0:  # eigenvector signs are arbitrary
            plane = plane * np.array([-1.0, 1.0])
        projected = tissue @ plane
        angles = np.arctan2(projected[:, 1], projected[:, 0])
        lo, hi = np.percentile(angles, [self.alpha, 100.0 - self.alpha])
        stains = plane @ np.array([[np.cos(lo), np.cos(hi)], [np.sin(lo), np.sin(hi)]])
        if abs(stains[:, 0] @ stains[:, 1]) > MAX_STAIN_COSINE:
            return None
        if stains[0, 0] < stains[0, 1]:  # haematoxylin absorbs more red light than eosin
            stains = stains[:, ::-1]
        conc = np.linalg.pinv(stains) @ od.T
        max_conc = np.percentile(conc, 99, axis=1)
        if (max_conc <= 1e-3).any():
            return None
        return stains, conc, max_conc

    def fit(self, images: list[np.ndarray]) -> MacenkoNormalizer:
        """Estimate the reference stain matrix + max concentrations from TRAIN images."""
        estimates = [self._estimate(self._optical_density(img)) for img in images]
        estimates = [e for e in estimates if e is not None]
        if not estimates:
            raise ValueError("Macenko: no reference image has enough stained tissue")
        stains = np.median([e[0] for e in estimates], axis=0)
        self.stain_matrix = stains / np.linalg.norm(stains, axis=0)
        self.max_conc = np.median([e[2] for e in estimates], axis=0)
        return self

    def transform(self, image: np.ndarray) -> np.ndarray:
        """uint8 RGB in -> uint8 RGB out; tiles without enough tissue are returned unchanged."""
        if self.stain_matrix is None or self.max_conc is None:
            raise RuntimeError("MacenkoNormalizer: call fit() or load() before transform()")
        estimate = self._estimate(self._optical_density(image))
        if estimate is None:
            return image.copy()
        _, conc, max_conc = estimate
        conc = conc * (self.max_conc / max_conc)[:, None]
        rgb = self.io * np.exp(-(self.stain_matrix @ conc)) - 1.0
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8).T.reshape(image.shape)

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            stain_matrix=self.stain_matrix,
            max_conc=self.max_conc,
            params=np.array([self.alpha, self.beta, self.io]),
        )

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
