"""Convert raw nuinsseg -> data/processed/nuinsseg/ (common format). OWNER: M3. Usage:
    python scripts/prepare_nuinsseg.py [--boundary-width 2]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.data.nuinsseg import convert_nuinsseg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/nuinsseg")
    ap.add_argument("--out-dir", default="data/processed/nuinsseg")
    ap.add_argument("--boundary-width", type=int, default=2)
    args = ap.parse_args()
    convert_nuinsseg(args.raw_dir, args.out_dir, boundary_width=args.boundary_width)


if __name__ == "__main__":
    main()
