"""Create the fixed image-level splits in data/splits/ (commit the JSON!). OWNER: M1. Usage:
    python scripts/make_splits.py --dataset monuseg --seed 42
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.data.splits import make_monuseg_split, make_nuinsseg_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="monuseg", choices=["monuseg", "nuinsseg"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    meta = f"data/processed/{args.dataset}/meta.csv"
    fn = make_monuseg_split if args.dataset == "monuseg" else make_nuinsseg_split
    print("wrote", fn(meta, seed=args.seed))


if __name__ == "__main__":
    main()
