"""Download raw datasets into data/raw/<dataset>/.

OWNER: M1 (MoNuSeg, TNBC), M3 (NuInsSeg)
STATUS: MoNuSeg links/checksums + download/verify helpers implemented (M1-02).

Rules (docs/data_card.md):
  * Never commit raw data to git. Keep a copy on the team Google Drive.
  * Record the exact file names + sizes + md5 you downloaded in ``CHECKSUMS``
    so everybody can verify their copy (``verify_checksums``).
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

DATASETS: dict[str, dict[str, Any]] = {
    "monuseg": {
        "page": "https://monuseg.grand-challenge.org/Data/",
        "licence": "CC BY-NC-SA 4.0",
        "notes": "Official train zip: 37 imgs 1000x1000 + XML polygons (30 original Kumar 2017 "
        "+ 7 added later). Test zip: 14 imgs 1000x1000 + XMLs. Links point to Google Drive.",
        "files": [
            {
                "filename": "MoNuSeg 2018 Training Data.zip",
                "url": "https://drive.google.com/file/d/1ZgqFJomqQGNnsx7w7QBzQQMVA16lbVCA/view?usp=sharing",
                "subdir": "train",
                "strip_prefix": "MoNuSeg 2018 Training Data/",
            },
            {
                "filename": "MoNuSegTestData.zip",
                "url": "https://drive.google.com/file/d/1NKkSQ5T0ZNQ8aUhh0a8Dt2YKYCQXIViw/view?usp=sharing",
                "subdir": "test",
                "strip_prefix": "MoNuSegTestData/",
            },
        ],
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
CHECKSUMS: dict[str, str] = {
    "MoNuSeg 2018 Training Data.zip": "dfe849bcb72daec2a78ae5ba0ad10ade",
    "MoNuSegTestData.zip": "0721da0cdbd267299e0463419d70e1a5",
}


def _md5_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase hexadecimal MD5 digest of a file in streaming chunks."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract_zip(zip_path: Path, dest_dir: Path, strip_prefix: str = "") -> None:
    """Extract a zip archive cleanly, skipping macOS metadata and blocking path traversal."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            member = info.filename
            base_name = Path(member).name
            if (
                info.is_dir()
                or member.startswith("__MACOSX/")
                or base_name.startswith("._")
                or base_name == ".DS_Store"
            ):
                continue
            rel = (
                member[len(strip_prefix) :]
                if strip_prefix and member.startswith(strip_prefix)
                else member
            )
            rel = rel.lstrip("/")
            if not rel:
                continue
            out = (dest_dir / rel).resolve()
            if not out.is_relative_to(root_resolved):
                raise RuntimeError(f"Unsafe zip member path outside target directory: {member!r}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                dst.write(src.read())


def _download_file(url: str, target: Path, manual_page: str) -> None:
    """Download ``url`` to ``target`` via gdown (Google Drive) or urllib."""
    target.parent.mkdir(parents=True, exist_ok=True)
    host = urlparse(url).netloc.lower()
    if "drive.google.com" in host or "docs.google.com" in host:
        try:
            import gdown
        except ImportError as exc:
            msg = (
                f"gdown is required to download {url}. Install it (`pip install gdown`) "
                f"or download manually from: {manual_page}"
            )
            print(msg)
            raise RuntimeError(msg) from exc
        try:
            out = gdown.download(url=url, output=str(target), quiet=False)
        except Exception as exc:
            msg = f"Failed to download {url} ({exc}). Please download manually from: {manual_page}"
            print(msg)
            raise RuntimeError(msg) from exc
        if not out or not target.is_file():
            msg = f"gdown did not produce {target}. Please download manually from: {manual_page}"
            print(msg)
            raise RuntimeError(msg)
        return

    try:
        urllib.request.urlretrieve(url, target)
    except Exception as exc:
        msg = f"Failed to download {url} ({exc}). Please download manually from: {manual_page}"
        print(msg)
        raise RuntimeError(msg) from exc


def _normalize_entry(entry: str | dict[str, Any]) -> dict[str, str]:
    if isinstance(entry, str):
        name = Path(urlparse(entry).path).name or "download.bin"
        return {"url": entry, "filename": name, "subdir": "", "strip_prefix": ""}
    url = str(entry["url"])
    filename = str(entry.get("filename") or Path(urlparse(url).path).name or "download.bin")
    return {
        "url": url,
        "filename": filename,
        "subdir": str(entry.get("subdir", "")),
        "strip_prefix": str(entry.get("strip_prefix", "")),
    }


def _has_data_files(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.is_file() and p.name != ".gitkeep" for p in folder.rglob("*"))


def download_dataset(name: str, raw_root: str | Path = "data/raw", force: bool = False) -> Path:
    """Download + extract one dataset into ``raw_root/name``. Return that folder."""
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Valid options: {sorted(DATASETS)}")

    spec = DATASETS[name]
    dest = Path(raw_root) / name
    dest.mkdir(parents=True, exist_ok=True)
    manual_page = str(spec["page"])
    entries = spec.get("files") or []
    if not entries:
        msg = (
            f"No download links configured for dataset {name!r}. "
            f"Please download it manually from: {manual_page}"
        )
        print(msg)
        raise RuntimeError(msg)

    expected_files: list[str] = []
    for raw_entry in entries:
        entry = _normalize_entry(raw_entry)
        target = dest / entry["filename"]
        expected_files.append(entry["filename"])

        if target.is_file() and not force:
            logger.info("Skipping existing archive: %s", target)
        else:
            _download_file(entry["url"], target, manual_page)

        if target.suffix.lower() == ".zip":
            extract_dir = dest / entry["subdir"] if entry["subdir"] else dest
            if entry["subdir"] and _has_data_files(extract_dir) and not force:
                logger.info("Skipping extraction (already populated): %s", extract_dir)
            else:
                _safe_extract_zip(target, extract_dir, strip_prefix=entry["strip_prefix"])

    results = verify_checksums(dest)
    for fname in expected_files:
        if fname in results and not results[fname]:
            logger.warning("Checksum mismatch or missing file for %s in %s", fname, dest)

    return dest


def verify_checksums(folder: str | Path) -> dict[str, bool]:
    """Return {filename: md5_ok} for every file listed in CHECKSUMS in ``folder``."""
    base = Path(folder)
    status: dict[str, bool] = {}
    for filename, expected_md5 in CHECKSUMS.items():
        path = base / filename
        if not path.is_file():
            status[filename] = False
        else:
            status[filename] = _md5_file(path).lower() == expected_md5.lower()
    return status
