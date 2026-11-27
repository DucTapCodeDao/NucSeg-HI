"""NuInsSeg -> common format (pretraining set, and fallback main dataset — Rủi ro 1).

OWNER: M3
STATUS: TODO

NuInsSeg ships per-organ folders with tissue images, label masks and
"ambiguous area" masks. Ambiguous regions must be EXCLUDED from the loss:
write them to ``ignore_masks/<id>.png`` (1 = ignore). The training loop and the
losses accept an ``ignore`` tensor (see nucseg.losses.base).

Output: data/processed/nuinsseg/{images,inst_masks,sem3_masks,ignore_masks}/ + meta.csv
meta.csv columns: id, organ, species (human|mouse), height, width, n_nuclei, fg_ratio
Expected: 665 images 512x512, ~30,698 nuclei, 31 organs.
"""

from __future__ import annotations

from pathlib import Path

from nucseg.utils.notimpl import todo


def convert_nuinsseg(raw_dir: str | Path = "data/raw/nuinsseg",
                     out_dir: str | Path = "data/processed/nuinsseg",
                     boundary_width: int = 2) -> None:
    """TODO(M3): read images, instance labels and ambiguous masks; reuse
    nucseg.data.targets.instance_to_sem3; write the common format + meta.csv."""
    raise todo("M3", "convert_nuinsseg")
