# Data card

| Bộ | Vai trò | Ảnh | Nhân | Kích thước | Giấy phép | Nguồn |
|---|---|---|---|---|---|---|
| MoNuSeg 2018 train | train/val (30/7) | 37 | 24.130 | 1000x1000, 40x, 10 cơ quan | CC BY-NC-SA 4.0 | https://monuseg.grand-challenge.org/Data/ |
| MoNuSeg 2018 test | test (1 lần) | 14 | 6.697 | 1000x1000, 7 cơ quan (có phổi + não) | CC BY-NC-SA 4.0 | như trên |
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
Bảng `TCGA prefix → cơ quan` khớp với `ORGAN_BY_TCGA_PREFIX` trong `src/nucseg/data/monuseg.py` và phân chia `data/splits/monuseg_split.json`:

| TCGA prefix | Cơ quan | Train/Test |
|---|---|---|
| `TCGA-18` | lung | 1 train / 0 val / 0 test |
| `TCGA-21` | lung | 2 train / 0 val / 0 test |
| `TCGA-2Z` | kidney | 0 train / 0 val / 1 test |
| `TCGA-38` | lung | 1 train / 0 val / 0 test |
| `TCGA-44` | lung | 0 train / 0 val / 1 test |
| `TCGA-49` | lung | 0 train / 1 val / 0 test |
| `TCGA-50` | lung | 1 train / 0 val / 0 test |
| `TCGA-69` | lung | 0 train / 0 val / 1 test |
| `TCGA-A6` | colon | 0 train / 0 val / 1 test |
| `TCGA-A7` | breast | 1 train / 1 val / 0 test |
| `TCGA-AC` | breast | 0 train / 0 val / 1 test |
| `TCGA-AO` | breast | 0 train / 0 val / 1 test |
| `TCGA-AR` | breast | 2 train / 0 val / 0 test |
| `TCGA-AY` | colon | 0 train / 1 val / 0 test |
| `TCGA-B0` | kidney | 3 train / 0 val / 0 test |
| `TCGA-BC` | liver | 1 train / 0 val / 0 test |
| `TCGA-CH` | prostate | 1 train / 0 val / 0 test |
| `TCGA-CU` | bladder | 0 train / 0 val / 1 test |
| `TCGA-DK` | bladder | 0 train / 1 val / 0 test |
| `TCGA-E2` | breast | 2 train / 0 val / 0 test |
| `TCGA-EJ` | prostate | 0 train / 0 val / 1 test |
| `TCGA-F9` | kidney | 1 train / 0 val / 0 test |
| `TCGA-FG` | brain | 1 train / 0 val / 1 test |
| `TCGA-G2` | bladder | 1 train / 0 val / 0 test |
| `TCGA-G9` | prostate | 4 train / 1 val / 0 test |
| `TCGA-GL` | kidney | 0 train / 0 val / 1 test |
| `TCGA-HC` | prostate | 0 train / 0 val / 1 test |
| `TCGA-HE` | kidney | 3 train / 0 val / 0 test |
| `TCGA-HT` | brain | 0 train / 0 val / 1 test |
| `TCGA-IZ` | kidney | 0 train / 0 val / 1 test |
| `TCGA-KB` | stomach | 1 train / 0 val / 0 test |
| `TCGA-MH` | kidney | 1 train / 0 val / 0 test |
| `TCGA-NH` | colon | 1 train / 0 val / 0 test |
| `TCGA-RD` | stomach | 0 train / 1 val / 0 test |
| `TCGA-UZ` | kidney | 1 train / 1 val / 0 test |
| `TCGA-XS` | cervix | 1 train / 0 val / 0 test |
| `TCGA-ZF` | bladder | 0 train / 0 val / 1 test |
