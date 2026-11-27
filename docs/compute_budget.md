# Ngân sách GPU (Rủi ro 5)

> TODO(M2, tuần 3): đo sau lần chạy U-Net đầu tiên.

| Mô hình | Batch | VRAM (GB) | s / 100 bước | Phút / run (max_steps) |
|---|---|---|---|---|
| U-Net | | | | |
| FCN | | | | |
| U-Net++ | | | | |
| Attention U-Net | | | | |

Tổng bắt buộc: 21 run x ~? phút = ? giờ GPU.

## Phân bổ (mỗi người dùng tài khoản Colab riêng; Kaggle dự phòng)
| Người | Run được giao |
|---|---|
| M1 | FCN seed 0,1,2 |
| M2 | U-Net (Bước 1 phần chia), Bước 2 U-Net |
| M3 | U-Net++ seed 0,1,2; pretrain NuInsSeg |
| M4 | Attention U-Net seed 0,1,2; watershed eval |
| M5 | Bước 1: 4 loss x 3 seed (chia bớt cho M1–M4 nếu thiếu GPU) |

Hết hạn mức: chuyển Kaggle, giảm 3 → 2 seed, resume từ `last.pt` (`--resume`).
