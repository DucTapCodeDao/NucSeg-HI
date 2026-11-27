"""Predict masks for arbitrary H&E images (used by the demo). OWNER: M4. Usage:
    python scripts/predict.py --config X.yaml --checkpoint best.pt --input img.png|folder --out preds/
Writes <name>_sem3.png, <name>_inst.png and <name>_overlay.png.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.utils.notimpl import todo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="outputs/predictions")
    ap.add_argument("--watershed", action="store_true")
    ap.parse_args()
    # TODO(M4): load model -> read_rgb -> (stain norm) -> normalize -> predict_full_image
    #           -> argmax / probs_to_instances -> overlay_mask -> save
    raise todo("M4", "scripts/predict.py")


if __name__ == "__main__":
    main()
