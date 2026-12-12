# Báo cáo kiểm tra dữ liệu — `monuseg`

- Tổng số ảnh: **51** | Tổng số nhân: **30,827**
- File số liệu chi tiết từng ảnh: `results/tables/qc_monuseg.csv`

## 1. Tổng hợp theo tập

| Tập | Số ảnh | Tổng nhân | FG ratio TB | Boundary ratio TB | DT nhân TB (px) | Trung vị DT (px) | Nhân < 30 px | Nhân chạm nhau | Vùng trắng TB |
|---|---|---|---|---|---|---|---|---|---|
| train | 30 | 19,839 | 24.38% | 7.60% | 368.7 | 286.0 | 54 | 6,974 | 6.01% |
| val | 7 | 4,291 | 28.46% | 8.31% | 464.3 | 376.0 | 2 | 1,362 | 4.11% |
| test | 14 | 6,697 | 21.41% | 6.43% | 447.6 | 404.0 | 0 | 1,081 | 7.43% |
| all | 51 | 30,827 | 24.13% | 7.38% | 399.2 | 327.0 | 56 | 9,417 | 6.14% |

## 2. Tổng hợp theo cơ quan

| Cơ quan | Train | Val | Test | Tổng ảnh | Tổng nhân | FG ratio TB | DT nhân TB (px) |
|---|---|---|---|---|---|---|---|
| bladder | 1 | 1 | 2 | 4 | 1,895 | 20.69% | 436.7 |
| brain | 1 | 0 | 2 | 3 | 1,456 | 20.29% | 418.1 |
| breast | 5 | 1 | 2 | 8 | 3,091 | 20.34% | 526.5 |
| cervix | 1 | 0 | 0 | 1 | 1,309 | 37.95% | 289.9 |
| colon | 1 | 1 | 1 | 3 | 1,167 | 23.87% | 613.7 |
| kidney | 9 | 1 | 3 | 13 | 11,404 | 23.81% | 271.5 |
| liver | 1 | 0 | 0 | 1 | 757 | 39.39% | 520.4 |
| lung | 5 | 1 | 2 | 8 | 4,002 | 28.61% | 571.8 |
| prostate | 5 | 1 | 2 | 8 | 3,191 | 20.97% | 525.8 |
| stomach | 1 | 1 | 0 | 2 | 2,555 | 34.49% | 270.0 |

## 3. Kiểm tra vấn đề dữ liệu (QC checks)

- **Mặt nạ rỗng (`n_nuclei == 0`):** 0 ảnh
- **Thiếu nhãn cơ quan (`unknown`):** 0 ảnh
- **Lệch giữa `inst_masks` và `sem3_masks`:** 0 ảnh
- **Ảnh có vùng trắng lớn (`white_ratio > 25%`):** 0 ảnh
- **Nhân rất nhỏ (< 30 px):** 56/30,827 (0.18%)
- **Nhân chạm nhau (4-connected):** 9,417/30,827 (30.55%)
- **Biến thiên màu nhuộm RGB trung bình trên mỗi ảnh:** R ∈ [91.2, 230.4] (std=29.6), G ∈ [47.5, 171.1] (std=29.2), B ∈ [105.4, 216.7] (std=24.2)
- **Đối chiếu MoNuSeg test foreground:** đạt **21.41%** (mốc tham chiếu kế hoạch: **≈ 21,6%**).
