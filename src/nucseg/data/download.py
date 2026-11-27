"""Download raw datasets into data/raw/<dataset>/.

OWNER: M1 (MoNuSeg, TNBC), M3 (NuInsSeg)
STATUS: URL registry ready, download logic TODO.

Rules (docs/data_card.md):
  * Never commit raw data to git. Keep a copy on the team Google Drive.
  * Record the exact file names + sizes + md5 you downloaded in ``CHECKSUMS``
    so everybody can verify their copy (``verify_checksums``).
"""

from __future__ import annotations

from pathlib import Path

from nucseg.utils.notimpl import todo

DATASETS: dict[str, dict] = {
    "monuseg": {
        "page": "https://monuseg.grand-challenge.org/Data/",
        "licence": "CC BY-NC-SA 4.0",
        "notes": "Train: 30 imgs 1000x1000 + XML polygons. Test: 14 imgs. "
        "Links on the page point to Google Drive; may need manual download (Rủi ro 1).",
        "files": [],  # TODO(M1): fill with direct links once found
    },
    "nuinsseg": {
        "page": "https://zenodo.org/records/10518968",
        "mirror": "https://www.kaggle.com/datasets/ipateam/nuinsseg",
        "licence": "CC BY 4.0",
        "notes": "665 imgs 512x512, ~1.6 GB, has ambiguous-area masks.",
        "files": [],  # TODO(M3)
    },
    "tnbc": {
        "page": "https://zenodo.org/records/2579118",
        "licence": "CC BY 4.0",
        "notes": "50 imgs 512x512, 25 MB, breast cancer, Institut Curie.",
        "files": [],  # TODO(M1)
    },
    "pannuke": {
        "page": "https://huggingface.co/datasets/RationAI/PanNuke",
        "licence": "CC BY-NC-SA 4.0",
        "notes": "OPTIONAL. Labels partly derived from MoNuSeg-family data -> not independent.",
        "files": [],
    },
}

# filename -> md5, filled by M1/M3 after the first successful download
CHECKSUMS: dict[str, str] = {}


def download_dataset(name: str, raw_root: str | Path = "data/raw", force: bool = False) -> Path:
    """Download + extract one dataset into ``raw_root/name``. Return that folder.

    TODO(M1/M3):
      * use ``urllib.request`` / ``requests`` (or ``gdown`` for Google Drive links)
      * skip files that already exist unless ``force``
      * extract zip archives, then call ``verify_checksums``
      * print a clear message with the manual-download page if a link fails
    """
    raise todo("M1", f"download_dataset({name!r})")


def verify_checksums(folder: str | Path) -> dict[str, bool]:
    """Return {filename: md5_ok} for every file listed in CHECKSUMS found in ``folder``.

    TODO(M1): hashlib.md5 in chunks; missing files -> False.
    """
    raise todo("M1", "verify_checksums")
