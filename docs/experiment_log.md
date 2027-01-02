# Nhật ký thí nghiệm

Ghi MỌI lần chạy chính thức (không cần ghi debug). Commit = `git rev-parse --short HEAD`.

| Ngày | Người | Bước | Config | Seed | Commit | Dice val | IoU val | Best step | Thời gian (phút) | Tài khoản/GPU | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2027-01-01 | M5 | 1 | `unet_ce.yaml` | 2 | `054a008` | 0.839509 | 0.725966 | 10500 | 39.25 | Colab / T4 | M5-07, đủ 20000 bước. |
| 2027-01-01 | M5 | 1 | `unet_dice.yaml` | 2 | `054a008` | 0.833872 | 0.717362 | 11000 | 39.57 | Colab / T4 | M5-07, đủ 20000 bước. |
| 2027-01-01 | M5 | 1 | `unet_ce_dice.yaml` | 2 | `054a008` | 0.838809 | 0.724811 | 8000 | 40.60 | Colab / T4 | M5-07, đủ 20000 bước. |

## Quyết định đã chốt
| Ngày | Quyết định | Căn cứ | Người đề xuất |
|---|---|---|---|
| 31/12/2026 | Commit train Bước 1 (cả 4 loss) = `054a008`; run đã chạy ở `a1410f5` vẫn tính | `main` sau PR 22, CI xanh; code, config, split giống hệt `a1410f5` | M5 |
| 01/01/2027 | Trọng số cuối của boundary loss: giữ `end = 1.0`, không sửa config | Chạy thử 3000 bước, seed 100 (`notebooks/05_boundary_pilot.ipynb`), Dice val cuối: CE+Dice 0,8369; `end` 1.0 / 0.1 / 0.01 = 0,8364 / 0,8374 / 0,8373. Quy tắc đặt trước: lấy `end` lớn nhất không kém đỉnh của chính nó và không kém CE+Dice quá 0,02 | M5 |
| 01/01/2027 | Quy tắc khi chọn loss Bước 1: nếu hòa (chênh lệch Dice val trung bình nhỏ hơn 1 độ lệch chuẩn qua các seed, lấy độ lệch chuẩn lớn hơn trong hai loss đang so) thì chọn CE+Dice, kể cả khi hòa với CE | Làm rõ `docs/experiment_protocol.md` mục 3; chốt khi chưa đủ 12 run (chưa có CE seed 0, 1 và boundary) | M5 |
| | Hàm mất mát tốt nhất (BEST.yaml) = ? | summary_step1_loss.md | M5 |
| | train.max_steps = ? | compute_budget.md | M2 |
| | Mô hình tốt nhất cho Bước 3 = ? | summary_step2_arch.md | cả nhóm |
| | Danh sách checkpoint chạy test | | cả nhóm |
