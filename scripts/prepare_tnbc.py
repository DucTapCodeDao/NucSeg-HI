"""Convert raw tnbc -> data/processed/tnbc/ (common format). OWNER: M1. Usage:
    python scripts/prepare_tnbc.py [--boundary-width 2]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.data.tnbc import convert_tnbc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/tnbc")
    ap.add_argument("--out-dir", default="data/processed/tnbc")
    ap.add_argument("--boundary-width", type=int, default=2)
    args = ap.parse_args()
    convert_tnbc(args.raw_dir, args.out_dir, boundary_width=args.boundary_width)


if __name__ == "__main__":
    main()
