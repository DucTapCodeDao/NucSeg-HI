# Báo cáo kiểm tra dữ liệu (sản phẩm bàn giao #2)

> Đã hoàn thành phần **MoNuSeg** (M1-12, M1-13) từ `python scripts/data_qc_report.py --dataset monuseg`.
> Số liệu từng ảnh: [`results/tables/qc_monuseg.csv`](../results/tables/qc_monuseg.csv) | Bảng tự động: [`docs/data_qc_monuseg.md`](data_qc_monuseg.md).
> Phần **NuInsSeg** (M3) và **TNBC** (M4) sẽ điền nếu nhóm chạy các bộ dữ liệu mở rộng.

## MoNuSeg

Ghi chú phạm vi: bộ train chính thức MoNuSeg 2018 có **37 ảnh** (30 ảnh gốc Kumar 2017 + 7 ảnh bổ sung) chia thành **30 train / 7 val** (`data/splits/monuseg_split.json`, phủ đủ 7 cơ quan đa ảnh và giữ cả 10 cơ quan trong train), cộng **14 ảnh test** chính thức. Tổng **51 ảnh** (`1000×1000`), **30.827 nhân**.

| Tập | Số ảnh | Số nhân | Tỷ lệ foreground | Diện tích nhân TB (px) | Nhân < 30 px | Nhân chạm nhau |
|---|---|---|---|---|---|---|
| train (30) | 30 | 19.839 | 24,38% | 368,7 (trung vị 286,0) | 54 | 6.974 |
| val (7) | 7 | 4.291 | 28,46% | 464,3 (trung vị 376,0) | 2 | 1.362 |
| test (14) | 14 | 6.697 | 21,41% (tham chiếu ≈ 21,6%) | 447,6 (trung vị 404,0) | 0 | 1.081 |

Theo cơ quan (tổng cộng 10 cơ quan trên 51 ảnh; không có ảnh `"unknown"`):

| Cơ quan | Train | Val | Test | Tổng ảnh | Số nhân | Foreground TB | DT nhân TB (px) |
|---|---|---|---|---|---|---|---|
| bladder | 1 | 1 | 2 | 4 | 1.895 | 20,69% | 436,7 |
| brain | 1 | 0 | 2 | 3 | 1.456 | 20,29% | 418,1 |
| breast | 5 | 1 | 2 | 8 | 3.091 | 20,34% | 526,5 |
| cervix | 1 | 0 | 0 | 1 | 1.309 | 37,95% | 289,9 |
| colon | 1 | 1 | 1 | 3 | 1.167 | 23,87% | 613,7 |
| kidney | 9 | 1 | 3 | 13 | 11.404 | 23,81% | 271,5 |
| liver | 1 | 0 | 0 | 1 | 757 | 39,39% | 520,4 |
| lung | 5 | 1 | 2 | 8 | 4.002 | 28,61% | 571,8 |
| prostate | 5 | 1 | 2 | 8 | 3.191 | 20,97% | 525,8 |
| stomach | 1 | 1 | 0 | 2 | 2.555 | 34,49% | 270,0 |

### Vấn đề phát hiện
- [x] Đa giác lệch / tự cắt / thoái hóa: phát hiện **5 vùng `< 3` đỉnh** trên 4 file XML tập train (`TCGA-50-5931`, `TCGA-E2-A1B5`, `TCGA-HE-7128` ×2, `TCGA-HE-7130`) và đã bỏ qua tự động khi parse. Một số đỉnh nằm sát/hơi vượt biên (`x ∈ [-2.93, 1002.08]`, `y ∈ [-2.81, 1001.90]`) được `skimage.draw.polygon` cắt gọn vào `[0, 999]`. Kiểm tra nhất quán `sem3 > 0 == inst > 0` đạt **51/51 ảnh** (0 ảnh lệch). Có **21 nhân** gắn `NegativeROA="1"` trong 2 ảnh train (`TCGA-HE-7129`, `TCGA-XS-A8TJ`) là chú thích nhân hợp lệ và được giữ lại.
- [x] Đa giác chồng nhau (cách xử lý): phát hiện **100.279 px** chồng lấn trên 37/37 ảnh train (~1,08% tổng foreground train) và **9.705 px** trên 14/14 ảnh test (~0,32% tổng foreground test). Đã chuẩn hóa quy tắc **later-polygon-wins** (đa giác đọc sau ghi đè điểm ảnh trùng trong `src/nucseg/data/monuseg.py`), đồng thời ghi nhận **9.417/30.827 nhân (30,55%)** chạm nhau (4-connected) — củng cố nhu cầu dùng lớp viền (`BOUNDARY = 2`) và hậu xử lý watershed (M4).
- [x] Ảnh có vùng trắng lớn: **0 ảnh** vượt ngưỡng `white_ratio > 25%` (`R,G,B > 220`). Tỷ lệ nền trắng trung bình toàn bộ chỉ **6,14%** (train 6,01%, val 4,11%, test 7,43%); cao nhất là `TCGA-B0-5710-01Z-00-DX1` (20,17%), `TCGA-21-5784-01Z-00-DX1` (15,82%) và `TCGA-EJ-A46H-01A-03-TSC` (15,37%).
- [x] Khác biệt màu nhuộm giữa bệnh viện/ảnh: độ sáng và sắc độ RGB trung bình biến thiên rất mạnh giữa các slide — `R ∈ [91,2; 230,4]` (std = 29,6), `G ∈ [47,5; 171,1]` (std = 29,2), `B ∈ [105,4; 216,7]` (std = 24,2) — củng cố lý do dùng tăng cường màu nhuộm HED/HSV jitter (M5) và thử nghiệm chuẩn hóa Macenko (tùy chọn).

## NuInsSeg
| Số ảnh | Số nhân | Foreground | % vùng mơ hồ | Số cơ quan |
|---|---|---|---|---|

## TNBC
| Số ảnh | Số nhân (connected components) | Foreground |
|---|---|---|

## Hình minh họa
`results/figures/qc_*.png` (overlay đa giác, histogram diện tích nhân, ảnh màu nhuộm từng bệnh viện — bổ sung ở bước trực quan hóa / báo cáo).
