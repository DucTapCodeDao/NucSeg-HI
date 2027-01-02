# Nhật ký thí nghiệm

Ghi MỌI lần chạy chính thức (không cần ghi debug). Commit = `git rev-parse --short HEAD`.

| Ngày | Người | Bước | Config | Seed | Commit | Dice val | IoU val | Best step | Thời gian (phút) | Tài khoản/GPU | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2027-01-01 | M3 | 1 | `unet_ce_dice.yaml` | 0 | `054a008` | 0.839290 | 0.725408 | 7500 | 41.60 | Colab / T4 | M3-06, đủ 20000 bước. Log train có 16 dòng trùng bước trong khoảng 9050–9200. |
| 2027-01-01 | M3 | 1 | `unet_ce_dice.yaml` | 1 | `054a008` | 0.839435 | 0.725513 | 8500 | 41.97 | Colab / T4 | M3-06, đủ 20000 bước. |
| 2027-01-01 | M3 | 2 | `unetpp_best_loss.yaml` | 0 | `054a008` | 0.839699 | 0.725924 | 7500 | 99.83 | CUDA | M3-07, CE + Dice, đủ 20000 bước. |
| 2027-01-02 | M3 | 2 | `unetpp_best_loss.yaml` | 1 | `054a008` | 0.838713 | 0.724494 | 7500 | 102.43 | CUDA | M3-07, CE + Dice, đủ 20000 bước. Log train có 12 dòng trùng bước 13050–13150. |
| 2027-01-02 | M3 | 2 | `unetpp_best_loss.yaml` | 2 | `054a008` | 0.838359 | 0.723932 | 3500 | 106.69 | CUDA | M3-07, CE + Dice, đủ 20000 bước. |

## Quyết định đã chốt
| Ngày | Quyết định | Căn cứ | Người đề xuất |
|---|---|---|---|
| | Hàm mất mát tốt nhất (BEST.yaml) = ? | summary_step1_loss.md | M5 |
| | train.max_steps = ? | compute_budget.md | M2 |
| | Mô hình tốt nhất cho Bước 3 = ? | summary_step2_arch.md | cả nhóm |
| | Danh sách checkpoint chạy test | | cả nhóm |
