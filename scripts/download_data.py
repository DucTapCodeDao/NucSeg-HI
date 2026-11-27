"""Download raw datasets. OWNER: M1/M3. Usage:
    python scripts/download_data.py --datasets monuseg nuinsseg tnbc
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.data.download import DATASETS, download_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["monuseg"], choices=sorted(DATASETS))
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for name in args.datasets:
        print(f"[download] {name}: {DATASETS[name]['page']}")
        download_dataset(name, args.raw_root, force=args.force)


if __name__ == "__main__":
    main()
