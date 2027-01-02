# Ngân sách GPU (Rủi ro 5)


| Mô hình | Batch | VRAM (GB) | s / 100 bước | Phút / run (max_steps) |
|---|---|---|---|---|
| U-Net | 8 | ~2,6 | 12,6 | 42 (20000 bước) |
| FCN | | | | |
| U-Net++ | | | | |
| Attention U-Net | | | | |

Tổng bắt buộc: 21 run x ~42 phút ≈ 14,7 giờ GPU (ước tính theo U-Net; run có boundary loss thêm khoảng 7–10 phút).

## Phân bổ Bước 1 — 4 hàm mất mát x 3 seed = 12 run, U-Net (M5 điều phối, hạn N13)

Mỗi người dùng tài khoản Colab riêng; Kaggle dự phòng. Config nằm trong `configs/experiments/step1_loss/`.

| Config | Seed 0 | Seed 1 | Seed 2 | Thư mục kết quả |
|---|---|---|---|---|
| `unet_ce.yaml` | M1 | M1 | M5 | `outputs/s1_unet_ce/seed<k>/` |
| `unet_dice.yaml` | M2 | M2 | M5 | `outputs/s1_unet_dice/seed<k>/` |
| `unet_ce_dice.yaml` | M3 | M3 | M5 | `outputs/s1_unet_ce_dice/seed<k>/` |
| `unet_ce_dice_boundary.yaml` | M4 | M4 | M5 | `outputs/s1_unet_ce_dice_boundary/seed<k>/` |

**Điều kiện để bắt đầu** (đủ cả 4 mới chạy, nếu không 12 run sẽ không so sánh được với nhau):

1. Trainer và evaluator đã merge vào `main` (M2-07, M2-08); `debug_tiny.yaml` chạy trọn trên dữ liệu thật (M2-09).
2. `train.max_steps` và `data.batch_size` đã chốt trong `configs/base.yaml` (M2-12).
3. Trọng số boundary (`end` trong `configs/loss/ce_dice_boundary.yaml`) đã được xem lại (M5): chạy thử ngày 01/01/2027, giữ `end = 1.0`.
4. Cả nhóm chạy cùng một commit của `main`; M5 thông báo commit đó khi đủ điều kiện 1–3: **`054a008`**.

**Lệnh chạy** (ví dụ M1):

```bash
python scripts/train.py --config configs/experiments/step1_loss/unet_ce.yaml --seeds 0 1
# bị ngắt phiên: chạy tiếp từng seed
python scripts/train.py --config configs/experiments/step1_loss/unet_ce.yaml --seeds 0 \
    --resume outputs/s1_unet_ce/seed0/checkpoints/last.pt
```

**Sau mỗi run:** ghi ngay một dòng vào `docs/experiment_log.md` (đủ commit, Dice val, thời gian).
Run lỗi hoặc NaN cũng ghi, và báo M5 trước khi chạy lại. Không sửa config riêng cho một run.

**Thời gian của boundary loss:** bản đồ khoảng cách tính trên CPU. Đo trên Colab T4 với 3000 bước: CE+Dice 6,33 phút,
CE+Dice+Boundary khoảng 7,5 phút, tức thêm khoảng 24 ms mỗi bước. Suy ra 20.000 bước: khoảng 50 phút mỗi run
`unet_ce_dice_boundary`, so với 42 phút của CE+Dice.

## Phân bổ Bước 2 và mở rộng

| Người | Run được giao |
|---|---|
| M1 | FCN seed 0,1,2 |
| M2 | U-Net seed 0,1,2 (tái dùng run Bước 1 có cùng loss với `BEST.yaml`) |
| M3 | U-Net++ seed 0,1,2; pretrain NuInsSeg (tùy chọn) |
| M4 | Attention U-Net seed 0,1,2; watershed eval; TNBC (tùy chọn) |
| M5 | Dự phòng: nhận seed của người hết GPU; `best_macenko.yaml` (tùy chọn) |

Hết hạn mức: chuyển Kaggle, giảm 3 → 2 seed, resume từ `last.pt` (`--resume`).
