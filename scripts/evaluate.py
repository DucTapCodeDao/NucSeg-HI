"""Evaluate a trained checkpoint on full images (val, or TNBC). OWNER: M2 (+M4 for instance).
The MoNuSeg TEST split is refused here — use scripts/run_test_once.py. Usage:
    python scripts/evaluate.py --config X.yaml --checkpoint outputs/<exp>/seed0/checkpoints/best.pt
    python scripts/evaluate.py --config configs/experiments/step3_extension/best_watershed.yaml \
        --checkpoint ... --instance
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

import torch  # noqa: E402

from nucseg.data.dataset import FullImageDataset  # noqa: E402
from nucseg.data.splits import load_split  # noqa: E402
from nucseg.engine.checkpoint import load_checkpoint  # noqa: E402
from nucseg.engine.evaluator import evaluate  # noqa: E402
from nucseg.models import build_model  # noqa: E402
from nucseg.utils.config import load_config  # noqa: E402
from nucseg.utils.io import write_json  # noqa: E402
from nucseg.utils.misc import get_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="val", help="val (MoNuSeg) | all (for TNBC)")
    ap.add_argument("--instance", action="store_true", help="also AJI/PQ (post-processing)")
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = get_device()
    model = build_model(cfg.model).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()
    ids = load_split(cfg.data.dataset, args.split)
    ds = FullImageDataset(cfg.paths.data_root, cfg.data.dataset, ids)
    with torch.no_grad():
        res = evaluate(model, ds, cfg, save_dir=args.save_dir,
                       instance=args.instance or cfg.eval.instance_metrics)
    out = Path(args.checkpoint).parent.parent / f"eval_{cfg.data.dataset}_{args.split}.json"
    write_json(out, res)
    print({k: v for k, v in res.items() if k != "per_image"}, "->", out)


if __name__ == "__main__":
    main()
