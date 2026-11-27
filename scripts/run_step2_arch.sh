#!/usr/bin/env bash
# Bước 2 — 4 kiến trúc với loss tốt nhất (configs/loss/BEST.yaml) x 3 seed.
# Mỗi người chạy mô hình của mình:  bash scripts/run_step2_arch.sh fcn 0 1 2
set -euo pipefail
MODEL=${1:?usage: run_step2_arch.sh <fcn|unet|unetpp|attention_unet> [seeds...]}
shift
SEEDS=${@:-0 1 2}
python scripts/train.py --config "configs/experiments/step2_arch/${MODEL}_best_loss.yaml" --seeds $SEEDS
