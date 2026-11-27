"""Train one config for one or more seeds. OWNER: M2. Usage:
    python scripts/train.py --config configs/experiments/step1_loss/unet_ce.yaml --seeds 0 1 2
    python scripts/train.py --config X.yaml --seeds 0 --set train.max_steps=500 data.batch_size=4
    python scripts/train.py --config X.yaml --seeds 1 --resume outputs/<exp>/seed1/checkpoints/last.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.engine.trainer import train  # noqa: E402
from nucseg.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="default: cfg.seeds (3 seeds, plan Mục 2)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. train.optimizer.lr=3e-4")
    ap.add_argument("--resume", default=None, help="checkpoint to resume (one seed only)")
    args = ap.parse_args()

    seeds = args.seeds or load_config(args.config, args.set).seeds
    if args.resume and len(seeds) != 1:
        ap.error("--resume needs exactly one --seeds value")
    for seed in seeds:
        cfg = load_config(args.config, [*args.set, f"seed={seed}"])
        print(f"=== {cfg.experiment.name} | seed {seed} ===")
        summary = train(cfg, resume=args.resume)
        print(summary)


if __name__ == "__main__":
    main()
