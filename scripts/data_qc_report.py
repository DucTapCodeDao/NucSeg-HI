"""Data QC report (deliverable #2). OWNER: M1 (M3 for NuInsSeg). Usage:
    python scripts/data_qc_report.py --dataset monuseg
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.data.qc import dataset_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="monuseg")
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()
    dataset_report(args.data_root, args.dataset,
                   out_csv=f"results/tables/qc_{args.dataset}.csv",
                   out_md=f"docs/data_qc_{args.dataset}.md")


if __name__ == "__main__":
    main()
