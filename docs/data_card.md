# Data card

| Bộ | Vai trò | Ảnh | Nhân | Kích thước | Giấy phép | Nguồn |
|---|---|---|---|---|---|---|
| MoNuSeg 2018 train | train/val (24/6) | 30 | ~21.600 | 1000x1000, 40x, 7 cơ quan | CC BY-NC-SA 4.0 | https://monuseg.grand-challenge.org/Data/ |
| MoNuSeg 2018 test | test (1 lần) | 14 | ~7.000 | 1000x1000, có phổi + não | CC BY-NC-SA 4.0 | như trên |
| NuInsSeg | pretrain / dự phòng | 665 | 30.698 | 512x512, 31 cơ quan người + chuột | CC BY 4.0 | https://zenodo.org/records/10518968 |
| TNBC v1.1 | kiểm tra ngoài | 50 | — | 512x512, vú, 11 bệnh nhân | CC BY 4.0 | https://zenodo.org/records/2579118 |
| PanNuke | tùy chọn | 7.901 | — | 256x256, 19 loại mô | CC BY-NC-SA 4.0 | https://huggingface.co/datasets/RationAI/PanNuke |

**Không dùng:** CoNSeP (cần đăng nhập, giấy phép không rõ), DSB 2018 (ảnh huỳnh quang).

## Quy tắc
1. Không commit dữ liệu vào git; bản gốc trên Google Drive nhóm, ghi md5 trong
   `src/nucseg/data/download.py::CHECKSUMS`.
2. Giấy phép NC (MoNuSeg, PanNuke): chỉ dùng cho mục đích học tập/phi thương mại; trích dẫn bài gốc.
3. Thử thách MoNuSeg cấm dữ liệu ngoài khi huấn luyện → kết quả pretrain báo cáo tách riêng.
4. Split theo **nguyên ảnh**, trước khi cắt patch.

## Định dạng sau xử lý
Xem [data/README.md](../data/README.md). Lớp: 0 nền, 1 lõi nhân, 2 viền nhân (`boundary_width` = 2 px mặc định).

## Ánh xạ cơ quan MoNuSeg
TODO(M1): điền bảng `TCGA prefix → cơ quan` (cũng ở `src/nucseg/data/monuseg.py`).

| TCGA prefix | Cơ quan | Train/Test |
|---|---|---|
| | | |
