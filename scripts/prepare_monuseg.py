"""Convert raw monuseg -> data/processed/monuseg/ (common format). OWNER: M1. Usage:
    python scripts/prepare_monuseg.py [--boundary-width 2]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.data.monuseg import convert_monuseg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/monuseg")
    ap.add_argument("--out-dir", default="data/processed/monuseg")
    ap.add_argument("--boundary-width", type=int, default=2)
    args = ap.parse_args()
    convert_monuseg(args.raw_dir, args.out_dir, boundary_width=args.boundary_width)


if __name__ == "__main__":
    main()
