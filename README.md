# NucSeg-HI

**Phân đoạn nhân tế bào trong ảnh mô bệnh học nhuộm H&E bằng học sâu:
so sánh FCN, U-Net, U-Net++, Attention U-Net và các hàm mất mát.**

Đồ án môn Nhập môn Học sâu, nhóm 5 thành viên (M1–M5). Kế hoạch đầy đủ:
[docs/KE_HOACH_DU_AN_PHAN_DOAN_NHAN_TE_BAO.txt](docs/KE_HOACH_DU_AN_PHAN_DOAN_NHAN_TE_BAO.txt).
Tiến độ thiết lập repo và kế hoạch 4 tuần: [SETUP_STATUS_AND_TODO.txt](SETUP_STATUS_AND_TODO.txt).
Checklist công việc: [CHECKLIST.md](CHECKLIST.md) · Sổ tay thành viên:
[docs/HUONG_DAN_THANH_VIEN.md](docs/HUONG_DAN_THANH_VIEN.md) · Git/GitHub:
[docs/HUONG_DAN_GITHUB.md](docs/HUONG_DAN_GITHUB.md).

---

## 1. Bài toán

| | |
|---|---|
| Đầu vào | Ảnh RGB H&E, 40x, nhiều cơ quan / bệnh viện |
| Đầu ra | Mặt nạ 3 lớp: `0` nền, `1` lõi nhân, `2` viền nhân → mặt nạ nhị phân + mặt nạ instance (watershed) |
| Chỉ số | Dice, IoU (bắt buộc); AJI, PQ (nếu báo cáo instance). Tính trên **ảnh gốc** sau ghép tile, trung bình ± độ lệch chuẩn qua **3 seed** |
| Dữ liệu | MoNuSeg 2018 (chính), NuInsSeg (pretrain/dự phòng), TNBC (kiểm tra ngoài) |

## 2. Cấu trúc repo

```
NucSeg-HI/
├── configs/                     # MỌI thí nghiệm = 1 file YAML (kế thừa qua _base_)
│   ├── base.yaml                #   cấu hình chung — quy tắc so sánh công bằng
│   ├── data/  model/  loss/  augment/
│   └── experiments/
│       ├── step1_loss/          #   Bước 1: 4 hàm mất mát trên U-Net
│       ├── step2_arch/          #   Bước 2: 4 kiến trúc với loss tốt nhất (loss/BEST.yaml)
│       ├── step3_extension/     #   Bước 3: Macenko, pretrain NuInsSeg, watershed, TNBC
│       └── debug_tiny.yaml      #   chạy thử pipeline trong vài phút
├── src/nucseg/                  # package Python
│   ├── data/                    #   tải, chuyển đổi, nhãn 3 lớp, split, Dataset, tiling, augment, Macenko, QC
│   ├── models/                  #   fcn, unet, unetpp, attention_unet (+ smp dự phòng), registry
│   ├── losses/                  #   ce, dice, boundary, combo
│   ├── metrics/                 #   dice, iou, aji, pq
│   ├── postprocess/             #   watershed tách nhân
│   ├── engine/                  #   trainer, evaluator, checkpoint, logger, optim, aggregate
│   ├── viz/                     #   overlay, biểu đồ
│   └── utils/                   #   config, seed, io, registry
├── scripts/                     # điểm chạy dòng lệnh (download → prepare → split → train → eval → aggregate)
├── tests/                       # pytest — tiêu chí nghiệm thu cho từng module
├── notebooks/                   # Colab: quickstart, khám phá dữ liệu, sanity check, phân tích, demo
├── data/                        # (gitignore) raw/ processed/ — chỉ commit data/splits/*.json
├── outputs/                     # (gitignore) checkpoint, log — đồng bộ Google Drive
├── results/                     # bảng kết quả (CSV/MD) + hình đã chọn lọc — ĐƯỢC commit
├── docs/                        # kế hoạch, giao thức thí nghiệm, data card, quy ước, nhật ký
├── report/                      # báo cáo cuối kỳ (mỗi người một phần)
└── slides/                      # slide thuyết trình
```

## 3. Cài đặt

**Google Colab (khuyến nghị)** — xem [docs/colab_guide.md](docs/colab_guide.md) hoặc mở
`notebooks/00_colab_quickstart.ipynb`:

```bash
!git clone https://github.com/<org-or-user>/NucSeg-HI.git && cd NucSeg-HI
!bash scripts/colab_setup.sh          # cài package + symlink data/outputs sang Google Drive
```

**Máy cá nhân**

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,smp,aug,stain]"
pre-commit install
pytest                                               # test chưa cài đặt sẽ được SKIP
```

## 4. Chạy lại toàn bộ (sau khi các module được cài đặt)

```bash
# 1) Dữ liệu — một lệnh (Mục tiêu 1)
make data            # = download_data → prepare_monuseg/nuinsseg/tnbc → make_splits
python scripts/data_qc_report.py --dataset monuseg
python scripts/sanity_check_batch.py --config configs/experiments/debug_tiny.yaml

# 2) Chạy thử pipeline
python scripts/train.py --config configs/experiments/debug_tiny.yaml --seeds 0

# 3) Bước 1 — hàm mất mát (U-Net, 4 cấu hình x 3 seed)
bash scripts/run_step1_loss.sh
#    -> M5 cập nhật configs/loss/BEST.yaml

# 4) Bước 2 — kiến trúc (mỗi người chạy mô hình của mình)
bash scripts/run_step2_arch.sh fcn 0 1 2

# 5) Tổng hợp bảng mean ± std
python scripts/aggregate_results.py      # -> results/tables/summary_<group>.{csv,md}

# 6) Tập test MoNuSeg — MỘT LẦN DUY NHẤT, tuần 7
python scripts/run_test_once.py --i-confirm-final-test --runs <config>=<checkpoint> ...
```

Ghi đè tham số không cần sửa file: `--set train.max_steps=500 data.batch_size=4`.

## 5. Quy tắc quan trọng

1. **So sánh công bằng**: cùng split, augmentation, crop 256, optimizer, LR schedule, số bước,
   tiêu chí chọn checkpoint (Dice val). `tests/test_config.py` kiểm tra tự động.
2. **Tập test MoNuSeg bị khóa**: `load_split("monuseg", "test")` báo lỗi; chỉ
   `scripts/run_test_once.py` được mở, và nó ghi `results/TEST_SET_LOCK.json`.
3. **Dữ liệu ngoài**: kết quả có pretrain NuInsSeg báo cáo **tách riêng**.
4. **Không commit dữ liệu / checkpoint** (giấy phép + dung lượng). Dùng Google Drive nhóm.
5. Mỗi PR cần ≥ 1 người review. Xem [CONTRIBUTING.md](CONTRIBUTING.md).

## 6. Phân công

| | Phần việc chung | Mô hình |
|---|---|---|
| **M1** | Dữ liệu: tải, XML→mask, QC, split, Dataset, tiling | FCN |
| **M2** | Khung huấn luyện, config, log, checkpoint, chỉ số Dice/IoU/AJI/PQ | U-Net |
| **M3** | NuInsSeg + thí nghiệm pretrain → fine-tune | U-Net++ |
| **M4** | Watershed, AJI/PQ, overlay, hình báo cáo, demo | Attention U-Net |
| **M5** | Hàm mất mát, augmentation, Macenko, chạy Bước 1 | — |

Chi tiết từng việc: [CHECKLIST.md](CHECKLIST.md), cách làm:
[docs/HUONG_DAN_THANH_VIEN.md](docs/HUONG_DAN_THANH_VIEN.md).

## 7. Giấy phép

Mã nguồn: MIT ([LICENSE](LICENSE)). Dữ liệu giữ giấy phép gốc (MoNuSeg, PanNuke: CC BY-NC-SA 4.0;
NuInsSeg, TNBC: CC BY 4.0) và **không** được phân phối lại trong repo này —
xem [docs/data_card.md](docs/data_card.md).
