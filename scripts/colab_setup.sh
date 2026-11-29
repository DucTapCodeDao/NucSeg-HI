#!/usr/bin/env bash
# Chạy trong cell Colab đầu tiên:   !bash scripts/colab_setup.sh
# Giả định Drive đã mount ở /content/drive (from google.colab import drive; drive.mount(...))
set -euo pipefail
DRIVE_ROOT=${DRIVE_ROOT:-/content/drive/MyDrive/NucSeg-HI}   # thư mục chung của nhóm (shortcut)
pip install -q -e ".[smp,aug,stain]"
mkdir -p "$DRIVE_ROOT/data/processed" "$DRIVE_ROOT/outputs"
# data/processed và outputs trỏ thẳng vào Drive -> checkpoint không mất khi bị ngắt phiên
for d in data/processed outputs; do
  if [ ! -L "$d" ]; then rm -rf "$d"; ln -s "$DRIVE_ROOT/$d" "$d"; fi
done
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi || true
