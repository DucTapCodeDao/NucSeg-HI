# data/

**Không commit ảnh/mặt nạ** (giấy phép + dung lượng). Bản gốc để trên Google Drive nhóm.
Chỉ `data/splits/*.json` được commit.

```
data/
├── raw/            # tải về nguyên trạng (scripts/download_data.py)
│   ├── monuseg/    # train/ (30 ảnh .tif + .xml), test/ (14 ảnh)
│   ├── nuinsseg/   # theo cơ quan: tissue images, label masks, ambiguous masks
│   └── tnbc/       # Slide_xx/ + GT_xx/
├── processed/      # định dạng chung (scripts/prepare_*.py)
│   └── <dataset>/
│       ├── images/<id>.png        RGB uint8
│       ├── inst_masks/<id>.png    uint16, 0 = nền, 1..N = nhân
│       ├── sem3_masks/<id>.png    uint8 {0 nền, 1 lõi, 2 viền}
│       ├── ignore_masks/<id>.png  uint8 {0,1}, 1 = bỏ qua (NuInsSeg vùng mơ hồ)
│       └── meta.csv               id, subset, organ, height, width, n_nuclei, fg_ratio
└── splits/
    ├── monuseg_split.json         # 24 train / 6 val / 14 test — CỐ ĐỊNH, commit
    ├── nuinsseg_split.json
    └── tnbc_split.json            # {"all": [...]} — chỉ đánh giá
```

Chi tiết nguồn, giấy phép, quy tắc: [docs/data_card.md](../docs/data_card.md).
