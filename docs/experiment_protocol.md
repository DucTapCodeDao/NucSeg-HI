# Giao thức thí nghiệm

## 1. So sánh công bằng (Mục 4.1)
Mọi run trong cùng một bước dùng chung: split (`data/splits/monuseg_split.json`), augmentation
(`configs/augment/default.yaml`), crop 256, optimizer AdamW + cosine (`configs/base.yaml`),
**cùng số bước** `train.max_steps`, cùng tiêu chí chọn checkpoint (`val/dice`, max).
Các mô hình tự cài đặt dùng cùng `base_channels`, `depth`, `norm`. Nếu chuyển sang encoder
pretrained (Rủi ro 2) thì **cả 4** mô hình cùng encoder. `tests/test_config.py` kiểm tra tự động.

## 2. Thứ tự (Mục 4.3)
| Bước | Nội dung | Config | Số run |
|---|---|---|---|
| 1 | CE, Dice, CE+Dice, CE+Dice+Boundary trên U-Net | `experiments/step1_loss/*` | 4 x 3 = 12 |
| — | M5 chọn loss tốt nhất → sửa `configs/loss/BEST.yaml` | | |
| 2 | FCN, U-Net++, Attention U-Net (+ U-Net) với BEST | `experiments/step2_arch/*` | 3 x 3 = 9 |
| 3 | Macenko, pretrain NuInsSeg, watershed, TNBC (mô hình tốt nhất) | `experiments/step3_extension/*` | tùy chọn |

Tổng bắt buộc: **21 run**. Nếu U-Net ở Bước 2 dùng cùng loss với một run ở Bước 1 thì tái dùng
kết quả đó (ghi rõ trong log).

## 3. Chọn loss tốt nhất
Tiêu chí: Dice val trung bình 3 seed cao nhất. Nếu chênh lệch < 1 độ lệch chuẩn → chọn loss
đơn giản hơn (CE+Dice) và ghi nhận "không khác biệt có ý nghĩa".

## 4. Đánh giá
- Dự đoán trên ảnh 1000x1000 đầy đủ: tile 256, overlap 64, trộn Gaussian.
- Dice/IoU trên mặt nạ nhị phân (lớp 1 ∪ 2), trung bình theo ảnh.
- AJI/PQ sau hậu xử lý (`cc` hoặc `watershed`); ngưỡng watershed chỉnh trên **val**.
- Báo cáo mean ± std qua seed 0, 1, 2 (`scripts/aggregate_results.py`).

## 5. Tập test MoNuSeg — chạy MỘT LẦN (Mục 3C)
- Không dùng để chọn mô hình, chỉnh siêu tham số, chọn ngưỡng, hay tính tham chiếu Macenko.
- Bị khóa trong code; chỉ `scripts/run_test_once.py --i-confirm-final-test` mở được.
- Trước khi chạy: cả nhóm chốt danh sách checkpoint trong `experiment_log.md`.
- Sau khi chạy: commit `results/TEST_SET_LOCK.json` + `results/tables/test_results*.csv`.

## 6. Dữ liệu ngoài
Kết quả dùng pretrain NuInsSeg → bảng **riêng**, ghi rõ "dùng dữ liệu ngoài".
PanNuke (nếu dùng) không độc lập hoàn toàn với MoNuSeg — ghi chú trong báo cáo.

## 7. Phạm vi (Mục 7.1)
Tối thiểu: FCN + U-Net + Bước 1, Dice/IoU, overlay. Chuẩn: + U-Net++, Attention U-Net, 3 seed.
Mở rộng: + pretrain, watershed AJI/PQ, TNBC, demo. **Cuối tuần 5** chưa có U-Net ổn định → chốt mức tối thiểu.
