"""Week-2 milestone: save a grid of one training batch (image | mask) to check alignment.
OWNER: M1 + M2. Usage:
    python scripts/sanity_check_batch.py --config configs/experiments/debug_tiny.yaml
Output: results/figures/sanity_batch.png  -> look at it! nuclei must sit exactly on the mask.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nucseg.data.augment import build_augmentation  # noqa: E402
from nucseg.data.dataset import PatchDataset, denormalize  # noqa: E402
from nucseg.data.splits import load_split  # noqa: E402
from nucseg.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="results/figures/sanity_batch.png")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ids = load_split(cfg.data.dataset, "train")
    ds = PatchDataset(cfg.paths.data_root, cfg.data.dataset, ids, cfg.data.crop_size,
                      samples_per_epoch=args.n, transform=build_augmentation(cfg.get("augment")))
    fig, axes = plt.subplots(2, args.n, figsize=(3 * args.n, 6))
    for i in range(args.n):
        s = ds[i]
        axes[0, i].imshow(denormalize(s["image"].permute(1, 2, 0).numpy()))
        axes[1, i].imshow(s["mask"].numpy(), vmin=0, vmax=2, cmap="viridis")
        axes[0, i].set_title(s["id"][:16], fontsize=7)
        for ax in axes[:, i]:
            ax.axis("off")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
