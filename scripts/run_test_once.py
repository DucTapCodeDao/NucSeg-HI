"""FINAL evaluation on the MoNuSeg TEST set — run ONCE, at the end (plan Mục 3C, tuần 7).

STATUS: guard implemented (repo setup); evaluation call uses M2's evaluator.

What it does:
  1. refuses to run without --i-confirm-final-test
  2. refuses if results/TEST_SET_LOCK.json already exists (it was run before),
     unless --rerun-reason "<why>" is given (the reason is logged and must be
     mentioned in the report)
  3. evaluates every listed (config, checkpoint) pair, writes results/tables/test_results.csv
  4. writes results/TEST_SET_LOCK.json (git commit, date, checkpoints) — COMMIT IT.

Usage (after the team agreed on the final checkpoints in docs/experiment_log.md):
    python scripts/run_test_once.py --i-confirm-final-test \
        --runs configs/experiments/step2_arch/unet_best_loss.yaml=outputs/s2_unet_best/seed0/checkpoints/best.pt ...
"""
import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

LOCK = Path("results/TEST_SET_LOCK.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="CONFIG=CHECKPOINT")
    ap.add_argument("--i-confirm-final-test", action="store_true")
    ap.add_argument("--rerun-reason", default=None)
    ap.add_argument("--instance", action="store_true")
    args = ap.parse_args()

    if not args.i_confirm_final_test:
        sys.exit("Refusing: add --i-confirm-final-test (the test set is used ONCE).")
    from nucseg.utils.io import read_json, write_json
    from nucseg.utils.misc import git_commit_hash

    history = []
    if LOCK.exists():
        if not args.rerun_reason:
            sys.exit(f"Refusing: {LOCK} exists, the test set was already evaluated. "
                     "Use --rerun-reason only for a documented bug fix.")
        history = read_json(LOCK).get("history", [])

    os.environ["NUCSEG_ALLOW_TEST"] = "1"
    import pandas as pd
    import torch

    from nucseg.data.dataset import FullImageDataset
    from nucseg.data.splits import load_split
    from nucseg.engine.checkpoint import load_checkpoint
    from nucseg.engine.evaluator import evaluate
    from nucseg.models import build_model
    from nucseg.utils.config import load_config
    from nucseg.utils.misc import get_device

    device = get_device()
    rows, per_image = [], []
    for item in args.runs:
        cfg_path, ckpt = item.split("=", 1)
        cfg = load_config(cfg_path)
        model = build_model(cfg.model).to(device)
        load_checkpoint(ckpt, model, map_location=device)
        model.eval()
        ds = FullImageDataset(cfg.paths.data_root, "monuseg", load_split("monuseg", "test"))
        with torch.no_grad():
            res = evaluate(model, ds, cfg, instance=args.instance or cfg.eval.instance_metrics)
        rows.append({"experiment": cfg.experiment.name, "checkpoint": ckpt,
                     **{f"test/{k}": v for k, v in res.items() if k != "per_image"}})
        per_image += [{"experiment": cfg.experiment.name, **r} for r in res.get("per_image", [])]

    Path("results/tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv("results/tables/test_results.csv", index=False)
    pd.DataFrame(per_image).to_csv("results/tables/test_results_per_image.csv", index=False)
    entry = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
             "git_commit": git_commit_hash(short=False), "runs": args.runs,
             "rerun_reason": args.rerun_reason}
    write_json(LOCK, {"history": [*history, entry]})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Locked: {LOCK} — commit it together with results/tables/test_results*.csv")


if __name__ == "__main__":
    main()
