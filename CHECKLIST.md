# CHECKLIST CÔNG VIỆC — NucSeg-HI (4 tuần)

Danh sách mọi đầu việc của đồ án, chia theo người phụ trách. Hạn tính theo ngày **N1 → N28**
(N1 = ngày đầu tiên, N28 = ngày nộp). Lịch và lý do chia việc: [SETUP_STATUS_AND_TODO.txt](SETUP_STATUS_AND_TODO.txt).
Hướng dẫn làm từng việc: [docs/HUONG_DAN_THANH_VIEN.md](docs/HUONG_DAN_THANH_VIEN.md).

Xem tiến độ (không cần sửa file):

```powershell
python scripts/checklist_progress.py
```

---

## Cách sử dụng (đọc trước khi sửa file này)

**Đánh dấu hoàn thành:** đổi `[ ]` thành `[x]` (chữ x thường) ở cột **Xong** của dòng đó. Chỉ sửa đúng hai ký tự đó.
Mẹo: nhấn `Ctrl+F` và gõ mã việc (ví dụ `M3-02`) để nhảy tới dòng cần sửa.

**Quy tắc để không xung đột giữa các nhánh:**

1. **Chỉ đánh dấu dòng của mình.** Mỗi dòng có đúng một người đánh dấu (cột *Phụ trách*, người ghi đầu tiên). Việc chung (`CN-xx`) do M2 đánh dấu.
2. **Đánh dấu trong chính nhánh làm việc đó.** Ví dụ làm `M1-03` trên nhánh `m1/feat/M1-03-parse-xml` thì đổi `[ ]` → `[x]` ở dòng `M1-03` trong cùng nhánh, cùng Pull Request. Khi PR được merge vào `main`, checklist trên `main` tự cập nhật. Không có `[x]` nào trên `main` cho việc chưa merge.
3. **Việc không có code** (tải dữ liệu, chạy thí nghiệm, viết slide…): đánh dấu trong PR ghi kết quả (ví dụ PR cập nhật `docs/experiment_log.md`), hoặc gom nhiều dấu vào một PR nhỏ tên `mX/docs/checklist-<ngày>`.
4. **Không đổi định dạng bảng.** Không căn thẳng cột, không đổi thứ tự dòng, không đổi mã việc, không chạy công cụ tự format Markdown cho file này. Căn lại cột làm *mọi* dòng thay đổi và gây xung đột với tất cả các nhánh khác.
5. **Thêm việc mới:** thêm một dòng **ở cuối phần của mình**, dùng mã kế tiếp (ví dụ sau `M4-15` là `M4-16`). Không dùng lại mã cũ. Muốn bỏ một việc thì ghi `(BỎ)` vào cột Mô tả và đánh `[x]`, không xóa dòng.
6. **Không tự ghi số liệu tổng hợp** (tổng số việc xong, phần trăm…) vào file. Dùng `scripts/checklist_progress.py`.
7. **Trước khi mở PR:** cập nhật nhánh với `main` (`git fetch origin` rồi `git merge origin/main`), xem [docs/HUONG_DAN_GITHUB.md](docs/HUONG_DAN_GITHUB.md).
8. **Nếu vẫn xung đột ở file này:** giữ lại **tất cả** dấu `[x]` của cả hai phía (một dòng là `[x]` ở bất kỳ phía nào thì kết quả là `[x]`), xóa các dòng `<<<<<<<`, `=======`, `>>>>>>>`, rồi commit. Đánh dấu ở phần của những người khác nhau sẽ merge tự động; xung đột thường chỉ xảy ra khi **một người** mở hai nhánh song song và đánh dấu hai dòng **liền nhau** (ví dụ `M1-03` và `M1-04`) — khi đó cứ xử lý như trên.

Ký hiệu trong cột Mô tả: **(TÙY CHỌN)** chỉ làm nếu còn thời gian/GPU; **(DỰ PHÒNG)** chỉ làm khi xảy ra rủi ro tương ứng.

---

## M1 — Dữ liệu + FCN

| STT | Công việc | Mô tả | Phụ trách | Hạn | Xong |
|---|---|---|---|---|---|
| M1-00 | Cài môi trường | Clone repo, `pip install -e ".[dev]"`, `pre-commit install`, chạy `pytest -rs` thấy danh sách TODO(M1) | M1 | N2 | [ ] |
| M1-01 | Tải MoNuSeg | Tải 30 ảnh train + 14 ảnh test (kèm XML) lên Google Drive nhóm. Không tải được trước N2 → báo nhóm ngay (Rủi ro 1) | M1 | N2 | [ ] |
| M1-02 | Ghi nguồn + md5 | Điền link và md5 từng file vào `DATASETS`, `CHECKSUMS` trong `src/nucseg/data/download.py` | M1 | N2 | [ ] |
| M1-03 | Đọc XML | Cài `parse_xml_polygons()` trong `src/nucseg/data/monuseg.py`; tạo file XML rút gọn 2–3 nhân trong `tests/fixtures/` để kiểm thử | M1 | N4 | [ ] |
| M1-04 | Đa giác → mặt nạ | Cài `polygons_to_instance_mask()` (uint16, ghi rõ cách xử lý đa giác chồng nhau) | M1 | N4 | [ ] |
| M1-05 | Chuyển đổi MoNuSeg | Cài `convert_monuseg()`, điền `ORGAN_BY_TCGA_PREFIX`, sinh `data/processed/monuseg/` + `meta.csv` | M1 | N4 | [ ] |
| M1-06 | Nhãn 3 lớp | Cài `instance_to_sem3()` trong `src/nucseg/data/targets.py`; chốt `boundary_width`. Test: `tests/test_targets.py` | M1 | N4 | [ ] |
| M1-07 | Chia split | Cài `make_monuseg_split()` (24 train / 6 val, phủ nhiều cơ quan, seed 42); commit `data/splits/monuseg_split.json`. Test: `tests/test_splits.py` | M1 | N4 | [ ] |
| M1-08 | PatchDataset | Cài `PatchDataset` trong `src/nucseg/data/dataset.py` (crop ngẫu nhiên 256, trả đúng dict chung) | M1 | N5 | [ ] |
| M1-09 | FullImageDataset | Cài `FullImageDataset` (ảnh nguyên, có thêm khóa `inst`) | M1 | N5 | [ ] |
| M1-10 | Kiểm tra batch | Chạy `scripts/sanity_check_batch.py`, xác nhận ảnh và mặt nạ khớp; đưa hình vào PR | M1 | N7 | [ ] |
| M1-11 | Mô hình FCN | Cài `FCN` trong `src/nucseg/models/fcn.py` (FCN-8s, skip bằng phép cộng, encoder giống U-Net). Test: `tests/test_models.py` | M1 | N10 | [ ] |
| M1-12 | Thống kê dữ liệu | Cài `image_stats()`, `dataset_report()` trong `src/nucseg/data/qc.py`; chạy `scripts/data_qc_report.py` | M1 | N11 | [ ] |
| M1-13 | Báo cáo kiểm tra dữ liệu | Điền `docs/data_qc_report.md` (sản phẩm #2) và bảng cơ quan trong `docs/data_card.md` | M1 | N11 | [ ] |
| M1-14 | Chạy Bước 1 | Chạy `unet_ce` seed 0 và 1; ghi `docs/experiment_log.md` | M1 | N13 | [ ] |
| M1-15 | Chạy Bước 2 | `bash scripts/run_step2_arch.sh fcn 0 1 2`; ghi `docs/experiment_log.md` | M1 | N19 | [ ] |
| M1-16 | Nháp báo cáo | Viết `report/sections/03_data.md` và phần FCN trong `02_related_work.md`, `04_method_models.md` | M1 | N21 | [ ] |
| M1-17 | Phân tích theo cơ quan | Bảng/biểu đồ Dice theo cơ quan từ `per_image`, nhận xét cơ quan khó (phổi, não) | M1 | N24 | [ ] |
| M1-18 | Slide | Slide phần dữ liệu + FCN | M1 | N26 | [ ] |

## M2 — Khung huấn luyện + U-Net (điều phối kỹ thuật)

| STT | Công việc | Mô tả | Phụ trách | Hạn | Xong |
|---|---|---|---|---|---|
| M2-00 | Cài môi trường | Clone repo, cài đặt, `pre-commit install`, `pytest -rs` | M2 | N1 | [ ] |
| M2-01 | Đưa repo lên GitHub | Tạo repo trống, `git push -u origin main` (theo `docs/HUONG_DAN_GITHUB.md` phần 3) | M2 | N1 | [ ] |
| M2-02 | Mời thành viên + bảo vệ main | Mời M1–M5; bật quy tắc bảo vệ nhánh `main` (PR + 1 approval + CI) | M2 | N1 | [ ] |
| M2-03 | CODEOWNERS + tên tài khoản | Điền username thật vào `.github/CODEOWNERS`; thay `<org-or-user>` trong README, docs, notebooks | M2 | N1 | [ ] |
| M2-04 | Google Drive nhóm | Tạo thư mục `NucSeg-HI` trên Drive, chia quyền Editor cho cả nhóm | M2 | N1 | [ ] |
| M2-05 | Issues + milestones | (TÙY CHỌN) Tạo Issue cho từng mã việc, milestone "Tuần 1" … "Tuần 4" | M2 | N2 | [ ] |
| M2-06 | Mô hình U-Net | Cài `UNetEncoder`, `UNet` trong `src/nucseg/models/unet.py`; merge sớm vì M3, M4 dùng lại encoder. Test: `tests/test_models.py` | M2 | N3 | [ ] |
| M2-07 | Vòng lặp huấn luyện | Cài `train()` trong `src/nucseg/engine/trainer.py` (theo 7 bước trong docstring, có `--resume`, `summary.json`) | M2 | N6 | [ ] |
| M2-08 | Đánh giá ảnh nguyên | Cài `predict_full_image()`, `evaluate()` trong `src/nucseg/engine/evaluator.py` (trả `per_image` có `organ`) | M2 | N6 | [ ] |
| M2-09 | Chạy thử end-to-end | `python scripts/train.py --config configs/experiments/debug_tiny.yaml --seeds 0` chạy trọn trên dữ liệu thật (cùng M1) | M2, M1 | N7 | [ ] |
| M2-10 | Dice + IoU | Cài `dice_score()`, `iou_score()` trong `src/nucseg/metrics/pixel.py`. Test: `tests/test_metrics.py` | M2 | N8 | [ ] |
| M2-11 | U-Net đầu tiên | Chạy U-Net chính thức đầu tiên; đo thời gian, VRAM; điền `docs/compute_budget.md` | M2 | N9 | [ ] |
| M2-12 | Chốt số bước huấn luyện | PR sửa `train.max_steps`, `data.batch_size` trong `configs/base.yaml` (mỗi run ≤ ~45–60 phút); cả nhóm duyệt | M2 | N9 | [ ] |
| M2-13 | Điểm quyết định N10 | Dice val U-Net ≥ ~0,70? Nếu không: kiểm tra dữ liệu cùng M1, rồi cân nhắc `smp_unet_resnet34` cho cả 4 mô hình | M2 | N10 | [ ] |
| M2-14 | Chạy Bước 1 | Chạy `unet_dice` seed 0 và 1; ghi `docs/experiment_log.md` | M2 | N13 | [ ] |
| M2-15 | Chạy Bước 2 | U-Net với `BEST.yaml` (tái dùng run Bước 1 nếu cùng loss) | M2 | N19 | [ ] |
| M2-16 | Bảng kết quả | `python scripts/aggregate_results.py`; commit `results/tables/summary_*.md` | M2 | N19 | [ ] |
| M2-17 | Nháp báo cáo | Viết `06_training_evaluation.md`, phần U-Net, `01_introduction.md` | M2 | N21 | [ ] |
| M2-18 | Chạy tập test MỘT LẦN | `scripts/run_test_once.py --i-confirm-final-test ...`; commit `results/TEST_SET_LOCK.json` + `results/tables/test_results*.csv` | M2 | N22 | [ ] |
| M2-19 | Ghép báo cáo | Ghép 9 phần trong `report/sections/` thành bản hoàn chỉnh | M2 | N25 | [ ] |
| M2-20 | Slide | Slide phần pipeline + bảng kết quả | M2 | N26 | [ ] |

## M3 — U-Net++ + Ghép tile (+ NuInsSeg)

| STT | Công việc | Mô tả | Phụ trách | Hạn | Xong |
|---|---|---|---|---|---|
| M3-00 | Cài môi trường | Clone repo, cài đặt, `pre-commit install`, `pytest -rs` | M3 | N2 | [ ] |
| M3-01 | Mô hình U-Net++ | Cài `UNetPlusPlus` trong `src/nucseg/models/unetpp.py` (skip dày đặc, `deep_supervision`, trả một tensor). Test: `tests/test_models.py` | M3 | N5 | [ ] |
| M3-02 | Vị trí tile + trọng số | Cài `tile_starts()`, `blend_weights()` trong `src/nucseg/data/tiling.py`. Test: `tests/test_tiling.py` | M3 | N6 | [ ] |
| M3-03 | Ghép tile có trộn | Cài `sliding_window_predict()`; vượt qua kiểm thử "mô hình đồng nhất" | M3 | N7 | [ ] |
| M3-04 | NuInsSeg làm bộ chính | (DỰ PHÒNG — chỉ khi M1 báo không tải được MoNuSeg) `convert_nuinsseg()` + `make_nuinsseg_split()` | M3 | N4 | [ ] |
| M3-05 | Tích hợp tiling | Cùng M2 đưa tiling vào `evaluator.py`; kiểm tra ảnh dự đoán 1000x1000 không có đường kẻ ở biên tile | M3 | N9 | [ ] |
| M3-06 | Chạy Bước 1 | Chạy `unet_ce_dice` seed 0 và 1; ghi `docs/experiment_log.md` | M3 | N13 | [ ] |
| M3-07 | Chạy Bước 2 | `bash scripts/run_step2_arch.sh unetpp 0 1 2` | M3 | N19 | [ ] |
| M3-08 | Pretrain NuInsSeg | (TÙY CHỌN — chỉ khi Bước 2 xong trước N18) tải + chuyển đổi NuInsSeg, pretrain → fine-tune; báo cáo tách riêng | M3 | N21 | [ ] |
| M3-09 | Nháp báo cáo | Phần U-Net++ (`02`, `04`) và phần ghép tile (`06`) | M3 | N21 | [ ] |
| M3-10 | Phân tích theo kích thước nhân | So sánh lỗi trên nhân nhỏ / lớn giữa các mô hình | M3 | N24 | [ ] |
| M3-11 | Slide | Slide phần U-Net++ và ghép tile | M3 | N26 | [ ] |

## M4 — Attention U-Net + AJI/PQ + Watershed + Hình ảnh

| STT | Công việc | Mô tả | Phụ trách | Hạn | Xong |
|---|---|---|---|---|---|
| M4-00 | Cài môi trường | Clone repo, cài đặt, `pre-commit install`, `pytest -rs` | M4 | N2 | [ ] |
| M4-01 | Mô hình Attention U-Net | Cài `AttentionGate`, `AttentionUNet` trong `src/nucseg/models/attention_unet.py` (lưu `last_attention`). Test: `tests/test_models.py` | M4 | N5 | [ ] |
| M4-02 | Chỉ số AJI | Cài `aggregated_jaccard_index()` trong `src/nucseg/metrics/instance.py`. Test: `tests/test_metrics.py` | M4 | N7 | [ ] |
| M4-03 | Chỉ số PQ | Cài `panoptic_quality()` (trả pq, dq, sq, tp, fp, fn); đối chiếu với code HoVer-Net trên 1–2 ảnh | M4 | N7 | [ ] |
| M4-04 | Ảnh overlay | Cài `overlay_mask()`, `overlay_contours()`, `error_map()`, `side_by_side()` trong `src/nucseg/viz/overlay.py` | M4 | N10 | [ ] |
| M4-05 | Biểu đồ | Cài `plot_training_curves()`, `plot_results_bar()`, `plot_per_organ()` trong `src/nucseg/viz/plots.py` | M4 | N12 | [ ] |
| M4-06 | Chạy Bước 1 | Chạy `unet_ce_dice_boundary` seed 0 và 1; ghi `docs/experiment_log.md` | M4 | N13 | [ ] |
| M4-07 | Watershed | Cài `probs_to_instances()` trong `src/nucseg/postprocess/watershed.py`; thử ngưỡng trên val. Test: `tests/test_watershed.py` | M4 | N14 | [ ] |
| M4-08 | Chạy Bước 2 | `bash scripts/run_step2_arch.sh attention_unet 0 1 2` | M4 | N19 | [ ] |
| M4-09 | AJI/PQ có/không watershed | Đánh giá mô hình tốt nhất bằng `best_watershed.yaml` (`scripts/evaluate.py --instance`); chốt ngưỡng vào `configs/base.yaml` | M4 | N20 | [ ] |
| M4-10 | Đánh giá TNBC | (TÙY CHỌN) Tải TNBC, cài `convert_tnbc()`, tạo `data/splits/tnbc_split.json`, chạy `best_eval_tnbc.yaml` | M4 | N21 | [ ] |
| M4-11 | Nháp báo cáo | Phần Attention U-Net và phần watershed + AJI/PQ | M4 | N21 | [ ] |
| M4-12 | Hình cho báo cáo | Overlay trường hợp tốt VÀ lỗi (sản phẩm #4), đường học, biểu đồ cột, Dice theo cơ quan → `results/figures/` | M4 | N24 | [ ] |
| M4-13 | Phân tích lỗi | Viết `report/sections/08_error_analysis.md` kèm hình | M4 | N24 | [ ] |
| M4-14 | Demo | (TÙY CHỌN) Cài `scripts/predict.py` + hoàn thiện `notebooks/04_demo.ipynb` | M4 | N26 | [ ] |
| M4-15 | Slide | Slide phần hình ảnh kết quả, watershed | M4 | N26 | [ ] |

## M5 — Hàm mất mát + Augmentation + Điều phối Bước 1

| STT | Công việc | Mô tả | Phụ trách | Hạn | Xong |
|---|---|---|---|---|---|
| M5-00 | Cài môi trường | Clone repo, cài đặt, `pre-commit install`, `pytest -rs` | M5 | N2 | [ ] |
| M5-01 | Cross-Entropy | Cài `CrossEntropyLoss.forward` trong `src/nucseg/losses/cross_entropy.py` (bỏ qua pixel `ignore`) | M5 | N4 | [ ] |
| M5-02 | Dice loss | Cài `DiceLoss.forward` trong `src/nucseg/losses/dice.py`. Test: `tests/test_losses.py` | M5 | N4 | [ ] |
| M5-03 | Boundary loss | Cài `signed_distance_map()`, `BoundaryLoss.forward` trong `src/nucseg/losses/boundary.py` | M5 | N6 | [ ] |
| M5-04 | Lịch trọng số | Cài `ComboLoss.current_weight` trong `src/nucseg/losses/combo.py` (tăng dần trọng số boundary) | M5 | N6 | [ ] |
| M5-05 | Augmentation | Cài `hed_jitter()`, `build_augmentation()` trong `src/nucseg/data/augment.py`. Test: `tests/test_augment.py` | M5 | N6 | [ ] |
| M5-06 | Phân công Bước 1 | Ghi bảng ai chạy run nào vào `docs/compute_budget.md`, nhắc mọi người ghi nhật ký | M5 | N9 | [ ] |
| M5-07 | Chạy Bước 1 | Chạy seed 2 của cả 4 cấu hình loss; theo dõi các run của người khác | M5 | N13 | [ ] |
| M5-08 | Chọn hàm mất mát | Theo `docs/experiment_protocol.md` mục 3; sửa `configs/loss/BEST.yaml`, ghi quyết định, báo cả nhóm | M5 | N14 | [ ] |
| M5-09 | Macenko | (TÙY CHỌN) Cài `MacenkoNormalizer` trong `src/nucseg/data/stain.py`; chạy `best_macenko.yaml` | M5 | N21 | [ ] |
| M5-10 | Hỗ trợ Bước 2 | (DỰ PHÒNG) Nhận chạy seed Bước 2 của người hết hạn mức GPU | M5 | N19 | [ ] |
| M5-11 | Nháp báo cáo | Viết `05_method_losses_augmentation.md` và phần kết quả Bước 1 | M5 | N21 | [ ] |
| M5-12 | Review chéo báo cáo | Đọc toàn bộ bản ghép, góp ý thống nhất thuật ngữ, số liệu | M5 | N25 | [ ] |
| M5-13 | Slide | Slide phần hàm mất mát + augmentation | M5 | N26 | [ ] |

## CN — Việc chung của cả nhóm (M2 đánh dấu)

| STT | Công việc | Mô tả | Phụ trách | Hạn | Xong |
|---|---|---|---|---|---|
| CN-01 | Họp tuần 1 | Họp N1 và N4; biên bản `docs/meeting_notes/` | M2, cả nhóm | N4 | [ ] |
| CN-02 | Mốc tuần 1 | debug_tiny chạy trên dữ liệu thật; ảnh sanity batch đúng; test mô hình + loss xanh | M2, cả nhóm | N7 | [ ] |
| CN-03 | Họp tuần 2 | Họp N8 và N11; biên bản | M2, cả nhóm | N11 | [ ] |
| CN-04 | Điểm quyết định phạm vi | Bước 1 xong chưa? Nếu chưa → chốt mức tối thiểu (FCN + U-Net + so sánh loss) | M2, cả nhóm | N14 | [ ] |
| CN-05 | Họp tuần 3 | Họp N15 và N18; biên bản | M2, cả nhóm | N18 | [ ] |
| CN-06 | Bảng so sánh 4 kiến trúc | Bảng mean ± std trên validation, kèm số tham số (`scripts/count_params.py`) | M2, cả nhóm | N19 | [ ] |
| CN-07 | Chốt checkpoint chạy test | Ghi danh sách checkpoint vào `docs/experiment_log.md`, cả nhóm đồng ý | M2, cả nhóm | N21 | [ ] |
| CN-08 | Họp tuần 4 | Họp N22 và N25; biên bản | M2, cả nhóm | N25 | [ ] |
| CN-09 | Tập thuyết trình | Tập trọn bài, bấm giờ, phân công người trình bày | M2, cả nhóm | N27 | [ ] |
| CN-10 | Nộp bài | Nộp báo cáo + slide + link repo; gắn tag `v1.0-nop-bai` trên GitHub | M2, cả nhóm | N28 | [ ] |
