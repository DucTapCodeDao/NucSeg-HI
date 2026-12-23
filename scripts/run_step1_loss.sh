#!/usr/bin/env bash
# Bước 1 — 4 hàm mất mát x 3 seed trên U-Net (M5). Chia seed cho nhiều tài khoản Colab:
#   bash scripts/run_step1_loss.sh 0      # chỉ seed 0
set -euo pipefail

# M3-06: chạy riêng U-Net CE + Dice với seed 0 và 1.
#   bash scripts/run_step1_loss.sh --m3-06
if [[ ${1:-} == --m3-06 ]]; then
  if (( $# != 1 )); then
    printf 'Usage: %s --m3-06\n' "$0" >&2
    exit 2
  fi
  python scripts/train.py --config configs/experiments/step1_loss/unet_ce_dice.yaml --seeds 0 1
  python scripts/aggregate_results.py
  printf '%s\n' 'Ghi kết quả seed 0 và 1 từ outputs/s1_unet_ce_dice/seed*/summary.json vào docs/experiment_log.md.'
  exit 0
fi

SEEDS=${@:-0 1 2}
for cfg in configs/experiments/step1_loss/*.yaml; do
  python scripts/train.py --config "$cfg" --seeds $SEEDS
done
python scripts/aggregate_results.py
