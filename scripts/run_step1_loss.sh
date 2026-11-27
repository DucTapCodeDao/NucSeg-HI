#!/usr/bin/env bash
# Bước 1 — 4 hàm mất mát x 3 seed trên U-Net (M5). Chia seed cho nhiều tài khoản Colab:
#   bash scripts/run_step1_loss.sh 0      # chỉ seed 0
set -euo pipefail
SEEDS=${@:-0 1 2}
for cfg in configs/experiments/step1_loss/*.yaml; do
  python scripts/train.py --config "$cfg" --seeds $SEEDS
done
python scripts/aggregate_results.py
