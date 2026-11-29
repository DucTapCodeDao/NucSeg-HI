# HƯỚNG DẪN CHO TỪNG THÀNH VIÊN — NucSeg-HI

Tài liệu này là "sổ tay sử dụng" cho từng người: bạn phụ trách gì, làm theo các bước nào,
kiểm tra thế nào là xong, cần tài liệu gì. Mã việc (ví dụ `M1-03`) trùng với
[CHECKLIST.md](../CHECKLIST.md). Lịch tổng: [SETUP_STATUS_AND_TODO.txt](../SETUP_STATUS_AND_TODO.txt).
Thao tác Git/GitHub: [HUONG_DAN_GITHUB.md](HUONG_DAN_GITHUB.md).

**Mục lục**
- [Phần 0 — Dành cho mọi người](#phần-0--dành-cho-mọi-người)
- [M1 — Dữ liệu + FCN](#m1--dữ-liệu--fcn)
- [M2 — Khung huấn luyện + U-Net](#m2--khung-huấn-luyện--u-net)
- [M3 — U-Net++ + Ghép tile](#m3--u-net--ghép-tile)
- [M4 — Attention U-Net + AJI/PQ + Watershed + Hình ảnh](#m4--attention-u-net--ajipq--watershed--hình-ảnh)
- [M5 — Hàm mất mát + Augmentation](#m5--hàm-mất-mát--augmentation)
- [Phụ lục — Tài nguyên chung](#phụ-lục--tài-nguyên-chung)

---

## Phần 0 — Dành cho mọi người

### 0.1. Cài đặt lần đầu (việc `Mx-00`)

```powershell
git clone https://github.com/<org-or-user>/NucSeg-HI.git
cd NucSeg-HI
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pre-commit install
pytest -rs
```

Trên máy cá nhân chỉ cần torch bản CPU để viết code và chạy test. Huấn luyện thật chạy trên
Colab: xem [colab_guide.md](colab_guide.md) và `notebooks/00_colab_quickstart.ipynb`.

### 0.2. Repo đã có sẵn những gì

- **Phần hạ tầng đã chạy được:** đọc config, registry, seed, đọc/ghi ảnh, checkpoint, logger,
  optimizer, bảng tổng hợp kết quả, khóa tập test.
- **Phần của bạn là các hàm "stub":** có đủ tên hàm, tham số, docstring mô tả việc cần làm, và
  dòng `raise todo("Mx", "...")`. Bạn viết phần thân hàm rồi **xóa dòng `raise todo`**.
- **Test đã viết sẵn:** hàm chưa làm thì test báo `SKIPPED ... TODO(Mx)`. Khi bạn làm xong, test tự
  chạy. Xong một việc nghĩa là test tương ứng chuyển từ SKIPPED sang PASSED.

Xem việc còn lại của bạn:

```powershell
pytest -rs | Select-String "TODO\(M3\)"
python scripts/checklist_progress.py --todo M3
```

### 0.3. Quy trình cho mỗi việc

1. Lấy code mới nhất: `git switch main` rồi `git pull`.
2. Tạo nhánh theo mã việc: `git switch -c m3/feat/M3-01-unetpp`.
3. Đọc docstring của hàm cần làm (đó là đặc tả) và test tương ứng (đó là tiêu chí nghiệm thu).
4. Viết code; chạy `pytest tests/test_models.py -rs` cho tới khi test liên quan PASSED.
5. Chạy `ruff check src scripts tests` và `pytest` toàn bộ.
6. Đổi `[ ]` → `[x]` ở dòng mã việc trong `CHECKLIST.md` (cùng nhánh).
7. Commit, push, mở Pull Request, gắn 1 người review (chi tiết: [HUONG_DAN_GITHUB.md](HUONG_DAN_GITHUB.md)).

### 0.4. Interface chung — không tự ý đổi

| Thành phần | Quy ước |
|---|---|
| Dataset | trả `dict`: `image` (3,H,W) float32, `mask` (H,W) int64 ∈ {0,1,2}, `ignore` (H,W) bool, `id` str; `FullImageDataset` thêm `inst` (H,W) int64 |
| Model | `forward(x)` với x (B,3,H,W) → logits (B,3,H,W), **không** softmax |
| Loss | `loss(logits, target, ignore=None, batch=None)` → tensor vô hướng |
| Lớp | 0 nền, 1 lõi nhân, 2 viền nhân (dùng hằng trong `nucseg.data.targets`) |
| Config | mọi siêu tham số nằm trong `configs/`; ghi đè bằng `--set key=value` |

Muốn đổi interface: báo nhóm trước, sửa docstring + test trong cùng PR.

### 0.5. Chạy một thí nghiệm (việc "Chạy Bước 1/2")

1. Mở `notebooks/00_colab_quickstart.ipynb` trên Colab, chọn GPU (T4), chạy các cell thiết lập.
2. Chạy: `!python scripts/train.py --config configs/experiments/step1_loss/unet_ce.yaml --seeds 0`.
3. Kết quả nằm trong `outputs/<tên-thí-nghiệm>/seed<k>/` (đã nối sang Google Drive).
4. Bị ngắt phiên: chạy lại cell thiết lập, rồi thêm `--resume outputs/<exp>/seed<k>/checkpoints/last.pt`.
5. Ghi một dòng vào `docs/experiment_log.md` (ngày, người, config, seed, commit, Dice val, thời gian).
6. **Không** commit checkpoint. Kết quả đưa vào repo qua `scripts/aggregate_results.py` (M2 làm).

### 0.6. Viết báo cáo

Mỗi người viết phần của mình trong `report/sections/` (Markdown). Mỗi phần nên có: mục tiêu,
phương pháp (kèm công thức nếu có), chi tiết cài đặt (siêu tham số, thư viện), kết quả/hình,
nhận xét, và trích dẫn (khóa BibTeX trong `report/references.bib`).

---

## M1 — Dữ liệu + FCN

**Vai trò:** người giữ đường găng của tuần 1. Cả nhóm chờ dữ liệu của bạn để chạy thật.
**File của bạn:** `src/nucseg/data/download.py`, `monuseg.py`, `targets.py`, `splits.py`
(`make_monuseg_split`), `dataset.py`, `qc.py`, `src/nucseg/models/fcn.py`.
**Ai chờ bạn:** M2 (Dataset để chạy trainer, N5), mọi người (dữ liệu để chạy Bước 1).
**Bạn chờ ai:** M2 (`UNetEncoder`, N3) cho FCN.

### Các bước

**Bước 1 — Tải dữ liệu (M1-01, M1-02, hạn N2)**
1. Vào https://monuseg.grand-challenge.org/Data/, tải bộ train (ảnh `.tif` + chú thích `.xml`) và test.
   Link thường trỏ tới Google Drive; nếu tải bằng code dùng `gdown`.
2. Tải lên thư mục Drive nhóm `NucSeg-HI/data/raw/monuseg/`, giữ nguyên cấu trúc gốc.
3. Kiểm tra: 30 ảnh train, 14 ảnh test, mỗi ảnh có một file XML cùng tên.
4. Tính md5 từng file (`Get-FileHash -Algorithm MD5 <file>` trên PowerShell) và ghi vào
   `CHECKSUMS` trong `download.py`; ghi link vào `DATASETS["monuseg"]["files"]`.
5. Không tải được trước N2 → nhắn nhóm ngay để M3 chuyển sang NuInsSeg (M3-04).

**Bước 2 — XML → mặt nạ (M1-03, M1-04, M1-05, hạn N4)**
1. Mở một file XML xem cấu trúc: mỗi nhân là một `Region`, các đỉnh nằm ở
   `Annotation/Regions/Region/Vertices/Vertex` với thuộc tính `X`, `Y` (số thực).
2. `parse_xml_polygons()`: dùng `xml.etree.ElementTree`, trả về list mảng (K, 2) theo thứ tự (x, y).
   Bỏ vùng có < 3 đỉnh và đếm số vùng bị bỏ.
3. `polygons_to_instance_mask()`: với nhân thứ i, `rr, cc = skimage.draw.polygon(y, x, shape)` rồi
   gán `inst[rr, cc] = i`. Lưu ý thứ tự (hàng = y, cột = x). Ghi rõ quy tắc khi hai đa giác chồng
   nhau (ví dụ đa giác sau ghi đè) và đếm số điểm ảnh chồng lấn cho báo cáo QC.
4. Tạo `tests/fixtures/monuseg_mini.xml` (2–3 nhân do bạn tự vẽ) và thêm test nhỏ đọc file đó.
5. `convert_monuseg()`: lặp qua ảnh → `read_rgb` → parse → mặt nạ instance → `instance_to_sem3` →
   ghi bằng `write_rgb`, `write_instance_mask`, `write_label_u8` (trong `nucseg.utils.io`).
   Ghi `meta.csv` với các cột `id, subset, organ, height, width, n_nuclei, fg_ratio`.
6. Điền `ORGAN_BY_TCGA_PREFIX` (mã TCGA → cơ quan) theo bảng trên trang MoNuSeg / bài báo Kumar 2017.

**Bước 3 — Nhãn 3 lớp (M1-06, hạn N4)**
1. Cách gợi ý: `b = skimage.segmentation.find_boundaries(inst, mode="inner")` cho viền dày 1 px; muốn
   dày hơn thì giãn (dilation) `b` nhưng chỉ giữ phần nằm trong nhân.
2. `sem = 0` ở nền, `1` ở nhân, `2` ở viền. Viền phải nằm giữa hai nhân chạm nhau (test kiểm tra
   phần lõi của hai nhân chạm nhau không được liền nhau).
3. Xem vài ảnh rồi chốt `boundary_width` (mặc định 2 px) trong `configs/base.yaml`.
4. Kiểm tra: `pytest tests/test_targets.py -rs`.

**Bước 4 — Split (M1-07, hạn N4)**
1. Đọc `meta.csv`. Ảnh test chính thức giữ nguyên trong `"test"`.
2. Từ 30 ảnh train chọn 6 ảnh val sao cho phủ nhiều cơ quan nhất (ví dụ mỗi cơ quan 1 ảnh cho 6
   cơ quan), dùng `random.Random(42)` để cố định.
3. Ghi JSON theo đúng mẫu trong docstring `splits.py` (có khóa `organs`). **Commit** file
   `data/splits/monuseg_split.json`.
4. Kiểm tra: `pytest tests/test_splits.py -rs` (3 test đang SKIP sẽ chạy).

**Bước 5 — Dataset (M1-08, M1-09, hạn N5)**
1. `PatchDataset.__init__`: đọc toàn bộ ảnh/mặt nạ vào RAM (`cache=True`), lưu `transform`,
   `stain_normalizer`.
2. `__len__` = `samples_per_epoch`. `__getitem__(i)`: chọn ngẫu nhiên một ảnh, crop ngẫu nhiên 256x256
   (pad nếu ảnh nhỏ hơn) → stain norm (nếu có) → `transform(image, mask, ignore)` → `normalize` →
   `torch.from_numpy(...).permute(2, 0, 1)`.
3. `FullImageDataset`: không crop, không augmentation, trả thêm `inst`.
4. Không có `ignore_masks/` thì `ignore` toàn `False`.

**Bước 6 — Kiểm tra batch (M1-10, hạn N7)**
`python scripts/sanity_check_batch.py --config configs/experiments/debug_tiny.yaml` → mở
`results/figures/sanity_batch.png`. Nhân phải nằm đúng trên mặt nạ, cả sau khi lật/xoay.

**Bước 7 — FCN (M1-11, hạn N10)**
1. Dùng lại `UNetEncoder` của M2 (cùng `base_channels`, `depth`) để so sánh công bằng.
2. Kiểu FCN-8s: conv 1x1 "score" (ra `num_classes` kênh) trên 3 tầng sâu nhất; upsample tầng sâu
   nhất x2 rồi **cộng** với score tầng trên, lặp lại, cuối cùng upsample về kích thước ảnh vào.
   Khác U-Net ở chỗ: cộng điểm số thay vì ghép (concat) đặc trưng, và không có khối conv giải mã.
3. Kiểm tra: `pytest tests/test_models.py -k fcn -rs`; `python scripts/count_params.py`.

**Bước 8 — Báo cáo kiểm tra dữ liệu (M1-12, M1-13, hạn N11)**
1. `image_stats()`: số nhân, tỷ lệ foreground, tỷ lệ viền, diện tích trung bình/trung vị
   (`skimage.measure.regionprops`), số nhân < 30 px, số nhân chạm nhau.
2. `dataset_report()`: tổng hợp theo tập và theo cơ quan, ghi CSV + Markdown.
3. Điền `docs/data_qc_report.md`. Đối chiếu: test ≈ 21,6 % foreground, ~21.600 nhân train, ~7.000 nhân test.
   Lệch nhiều thì khả năng cao có lỗi chuyển đổi.

**Bước 9 — Thí nghiệm, báo cáo, slide (M1-14 → M1-18):** theo Phần 0.5 và 0.6.

### Tài nguyên
- MoNuSeg: https://monuseg.grand-challenge.org/Data/ — bài báo Kumar et al., IEEE TMI 2017
- scikit-image: `skimage.draw.polygon`, `skimage.segmentation.find_boundaries`,
  `skimage.measure.regionprops` — https://scikit-image.org/docs/stable/api/api.html
- `xml.etree.ElementTree`: https://docs.python.org/3/library/xml.etree.elementtree.html
- `gdown` (tải từ Google Drive): https://github.com/wkentaro/gdown
- PyTorch Dataset/DataLoader: https://pytorch.org/tutorials/beginner/basics/data_tutorial.html
- FCN: Long et al., CVPR 2015 — https://arxiv.org/abs/1411.4038

### Lỗi hay gặp
- Nhầm thứ tự (x, y) với (hàng, cột) → mặt nạ bị lật/lệch. Luôn kiểm tra bằng overlay.
- Ảnh `.tif` có 4 kênh (RGBA) → `read_rgb` đã bỏ kênh alpha, đừng đọc bằng hàm khác.
- Lưu mặt nạ instance bằng uint8 → mất nhân khi ảnh có > 255 nhân. Luôn dùng `write_instance_mask`.
- Crop ảnh và mặt nạ ở hai vị trí khác nhau. Dùng cùng một cặp tọa độ.

---

## M2 — Khung huấn luyện + U-Net

**Vai trò:** điều phối kỹ thuật; quản trị repo GitHub; người viết vòng lặp huấn luyện chung.
**File của bạn:** `src/nucseg/models/unet.py`, `src/nucseg/engine/trainer.py`, `evaluator.py`,
`src/nucseg/metrics/pixel.py`, `configs/base.yaml` (giữ quyền duyệt), `scripts/run_test_once.py` (chạy).
**Ai chờ bạn:** M3, M4 (`UNetEncoder`, N3), mọi người (trainer, N6).
**Bạn chờ ai:** M1 (Dataset, N5), M3 (tiling, N7).

### Các bước

**Bước 1 — Quản trị repo (M2-01 → M2-05, hạn N1–N2)**
Làm theo [HUONG_DAN_GITHUB.md](HUONG_DAN_GITHUB.md) phần 2–5: tạo repo, push, mời thành viên, bảo vệ
`main`, điền `.github/CODEOWNERS`, thay `<org-or-user>`, tạo thư mục Drive nhóm (theo
[colab_guide.md](colab_guide.md)).

**Bước 2 — U-Net (M2-06, hạn N3)** — làm trước tiên vì M3, M4 cần encoder.
1. `UNetEncoder`: `ConvBlock(in, c0)` rồi `depth-1` lần `Down(c_i, c_{i+1})`, với
   `channels_for(base_channels, depth)` (mặc định 32, 64, 128, 256, 512). `forward` trả list đặc trưng.
2. `UNet`: decoder đối xứng — mỗi tầng: upsample x2 (bilinear + conv 1x1 giảm kênh, hoặc
   `ConvTranspose2d`) → `torch.cat([skip, x], 1)` → `ConvBlock`. Cuối: conv 1x1 ra `num_classes`.
3. Dùng `padding=1` nên đầu ra cùng kích thước đầu vào; dùng `upsample_like` nếu lệch kích thước.
4. Kiểm tra: `pytest tests/test_models.py -k unet -rs`. Mở PR nhỏ và merge sớm.

**Bước 3 — Vòng lặp huấn luyện (M2-07, hạn N6)** — docstring `trainer.py` liệt kê 7 bước. Khung gợi ý:

```python
set_seed(cfg.seed)
run = run_dir(cfg.paths.output_root, cfg.experiment.name, cfg.seed)
save_config(cfg, run / "config.yaml")
model = build_model(cfg.model).to(device)
loss_fn = build_loss(cfg.loss)
opt = build_optimizer(model.parameters(), cfg.train.optimizer)
sched = build_scheduler(opt, cfg.train.scheduler, cfg.train.max_steps)
scaler = torch.amp.GradScaler("cuda", enabled=cfg.train.amp)
step = 0
while step < cfg.train.max_steps:
    for batch in loader:              # DataLoader vô hạn: lặp lại khi hết
        with torch.autocast("cuda", enabled=cfg.train.amp):
            logits = model(batch["image"].to(device))
            loss = loss_fn(logits, batch["mask"].to(device), batch["ignore"].to(device), batch)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        if hasattr(loss_fn, "set_progress"): loss_fn.set_progress(step / cfg.train.max_steps)
        # log mỗi log_every; evaluate mỗi val_every; lưu best.pt / last.pt
```

Bắt buộc: `--resume` (đọc `last.pt`, khôi phục `step`), `summary.json` cuối run (định dạng trong
docstring) — `scripts/aggregate_results.py` đọc file này. Dùng `worker_init_fn` cho DataLoader.

**Bước 4 — Evaluator (M2-08, hạn N6)**
1. `predict_full_image()`: gọi `sliding_window_predict(lambda x: model(x).softmax(1), image, ...)`.
   Trước khi M3 xong tiling (N7), tạm pad ảnh lên bội số 32 rồi đưa cả ảnh vào mô hình.
2. `evaluate()`: với mỗi ảnh, `pred_bin = probs.argmax(0) > 0` → `dice_score`, `iou_score` so với
   `mask > 0`; nếu `instance=True` gọi hậu xử lý (`binary_connected_components` hoặc
   `probs_to_instances`) rồi AJI/PQ (M4). Trả trung bình và `per_image` (có `organ` từ `meta.csv`).

**Bước 5 — Dice, IoU (M2-10, hạn N8):** công thức trong docstring; quy ước ảnh rỗng đã ghi trong
test. Kiểm tra: `pytest tests/test_metrics.py -k "dice or empty" -rs`.

**Bước 6 — Chạy U-Net đầu tiên và chốt cấu hình (M2-09, M2-11, M2-12, hạn N7–N9)**
1. Chạy `debug_tiny` cùng M1 đến khi không lỗi.
2. Chạy một run U-Net thật, ghi lại: VRAM, giây/100 bước, Dice val theo bước (xem `metrics.csv`).
3. Chọn `max_steps` sao cho một run ≤ ~45–60 phút trên T4 mà Dice val đã gần bão hòa; chọn
   `batch_size` lớn nhất vừa VRAM. Điền `docs/compute_budget.md`, mở PR sửa `configs/base.yaml`.

**Bước 7 — Điểm quyết định N10 (M2-13):** Dice val U-Net < ~0,70 → cùng M1 kiểm tra overlay mặt nạ,
chuẩn hóa ảnh, lệch nhãn. Vẫn kém → đề xuất nhóm chuyển cả 4 mô hình sang encoder pretrained
(`configs/model/smp_unet_resnet34.yaml`, Rủi ro 3).

**Bước 8 — Tổng hợp và tập test (M2-15 → M2-18)**
1. `python scripts/aggregate_results.py` → commit `results/tables/summary_*.md`.
2. N22: sau khi nhóm chốt danh sách checkpoint (CN-07):
   `python scripts/run_test_once.py --i-confirm-final-test --runs <config>=<checkpoint> ...`.
   Chạy **một lần**. Commit `results/TEST_SET_LOCK.json` và `results/tables/test_results*.csv`.

**Bước 9 — Ghép báo cáo (M2-19):** gộp 9 phần, thống nhất thuật ngữ, số liệu khớp bảng; xuất PDF
(lệnh pandoc trong `report/README.md`).

### Tài nguyên
- U-Net: Ronneberger et al., MICCAI 2015 — https://arxiv.org/abs/1505.04597
- PyTorch AMP: https://pytorch.org/docs/stable/amp.html
- Lưu/khôi phục checkpoint: https://pytorch.org/tutorials/beginner/saving_loading_models.html
- Khả năng tái lập kết quả (seed): https://pytorch.org/docs/stable/notes/randomness.html
- segmentation_models_pytorch (phương án dự phòng): https://smp.readthedocs.io/
- GitHub Docs (quản trị repo): https://docs.github.com/en/repositories

### Lỗi hay gặp
- Quên `model.eval()` + `torch.no_grad()` khi đánh giá → BatchNorm cập nhật sai, tốn bộ nhớ.
- Tính Dice trên patch thay vì ảnh nguyên → sai quy định đánh giá của đồ án.
- So sánh mô hình bằng số epoch khác nhau → không công bằng. Luôn dùng `max_steps`.
- Chọn checkpoint theo loss train → sai; tiêu chí là `val/dice`.

---

## M3 — U-Net++ + Ghép tile

**Vai trò:** cài U-Net++ và cơ chế ghép tile khi suy luận; phương án dự phòng dữ liệu NuInsSeg.
**File của bạn:** `src/nucseg/models/unetpp.py`, `src/nucseg/data/tiling.py`,
`src/nucseg/data/nuinsseg.py`, `make_nuinsseg_split` trong `splits.py`.
**Ai chờ bạn:** M2 (tiling cho evaluator, N7).
**Bạn chờ ai:** M2 (`UNetEncoder`, N3). Tuần 1 bạn không cần dữ liệu thật.

### Các bước

**Bước 1 — U-Net++ (M3-01, hạn N5)**
1. Dùng `UNetEncoder` của M2 → có X^{i,0} với i = 0..depth-1.
2. Nút lồng nhau: `X^{i,j} = ConvBlock(cat(X^{i,0}, ..., X^{i,j-1}, up(X^{i+1,j-1})))` với j ≥ 1.
   Số kênh vào = `j * c_i + c_{i+1}` (nếu upsample giữ nguyên kênh). Tạo các khối trong
   `nn.ModuleDict` với khóa `f"x{i}_{j}"`.
3. Đầu ra: conv 1x1 trên X^{0,depth-1}. Nếu `deep_supervision=True`: thêm conv 1x1 trên
   X^{0,1}…X^{0,depth-1}; khi train trả **trung bình** các đầu ra, khi eval trả đầu cuối. Luôn trả
   một tensor (B, C, H, W) để trainer chung không phải sửa. Ghi rõ lựa chọn trong báo cáo.
4. Kiểm tra: `pytest tests/test_models.py -k unetpp -rs`; ghi số tham số (lớn hơn U-Net).

**Bước 2 — Ghép tile (M3-02, M3-03, hạn N6–N7)**
1. `tile_starts(length, tile, overlap)`: bước nhảy `stride = tile - overlap`; các vị trí
   `0, stride, 2*stride, ...` cho tới khi vượt `length - tile`, rồi thêm `length - tile` làm tile
   cuối (căn sát mép). `length < tile` → `[0]`. Ví dụ `tile_starts(1000, 256, 64)` →
   `[0, 192, 384, 576, 744]`.
2. `blend_weights(tile, "gaussian")`: Gaussian 2D tâm ở giữa, `sigma = tile * 0.125`, chuẩn hóa về
   max = 1, kẹp giá trị nhỏ nhất > 0 (ví dụ `np.maximum(w, 1e-3)`) để không chia cho 0.
3. `sliding_window_predict()`: pad ảnh nếu nhỏ hơn tile → tạo danh sách tile theo
   `tile_starts` cho cả hai trục → chạy theo lô `batch_size` → cộng dồn `out * w` và `w` vào hai tensor
   → chia → cắt bỏ phần pad.
4. Kiểm tra: `pytest tests/test_tiling.py -rs` — đặc biệt test "mô hình đồng nhất"
   (`lambda x: x` phải trả lại đúng ảnh gốc với mọi kích thước, Rủi ro 4).

**Bước 3 — Tích hợp (M3-05, hạn N9):** cùng M2 thay phần pad tạm trong `predict_full_image()` bằng
tiling; xem ảnh dự đoán 1000x1000, không được có đường kẻ dọc/ngang ở biên tile.

**Bước 4 — Dự phòng NuInsSeg (M3-04, chỉ khi M1 báo không tải được MoNuSeg)**
1. Tải từ Zenodo (https://zenodo.org/records/10518968) hoặc Kaggle.
2. `convert_nuinsseg()`: mỗi cơ quan có ảnh, mặt nạ nhãn, mặt nạ vùng mơ hồ → ghi định dạng chung;
   vùng mơ hồ ghi vào `ignore_masks/` (1 = bỏ qua).
3. `make_nuinsseg_split()`: chia theo nguyên ảnh, để riêng vài cơ quan làm test.

**Bước 5 — Thí nghiệm (M3-06, M3-07):** theo Phần 0.5.

**Bước 6 — Pretrain NuInsSeg (M3-08, TÙY CHỌN, chỉ khi Bước 2 xong trước N18)**
1. Chuyển đổi NuInsSeg như Bước 4.
2. Chạy `configs/experiments/step3_extension/pretrain_nuinsseg.yaml`, rồi
   `finetune_monuseg_from_nuinsseg.yaml` (dùng `train.init_from`; nhờ M2 nếu trainer chưa hỗ trợ).
3. Đổi `model/` trong hai file trên thành mô hình tốt nhất sau Bước 2; chọn LR fine-tune nhỏ hơn.
4. Báo cáo bảng **riêng**, ghi rõ "có dùng dữ liệu ngoài".

**Bước 7 — Phân tích lỗi theo kích thước nhân (M3-10):** chia nhân GT theo diện tích (ví dụ tam
phân vị), tính tỷ lệ phát hiện / Dice theo nhóm cho từng mô hình.

### Tài nguyên
- UNet++: Zhou et al., DLMIA 2018 — https://arxiv.org/abs/1807.10165
- Code tham khảo chính thức: https://github.com/MrGiovanni/UNetPlusPlus
- Ghép tile Gaussian kiểu nnU-Net: https://github.com/MIC-DKFZ/nnUNet
- NuInsSeg: https://zenodo.org/records/10518968 — Mahbod et al., Scientific Data 2024
- `torch.nn.functional.pad`: https://pytorch.org/docs/stable/generated/torch.nn.functional.pad.html

### Lỗi hay gặp
- Tile cuối không phủ hết mép phải/dưới → viền ảnh bị thiếu dự đoán.
- Trọng số bằng 0 ở mép → chia cho 0 ra NaN.
- Deep supervision trả list → trainer chung bị lỗi. Luôn trả một tensor.

---

## M4 — Attention U-Net + AJI/PQ + Watershed + Hình ảnh

**Vai trò:** mô hình Attention U-Net; chỉ số mức đối tượng; tách nhân dính; toàn bộ hình ảnh của báo cáo.
**File của bạn:** `src/nucseg/models/attention_unet.py`, `src/nucseg/metrics/instance.py`,
`src/nucseg/postprocess/watershed.py`, `src/nucseg/viz/overlay.py`, `plots.py`,
`src/nucseg/data/tnbc.py`, `scripts/predict.py`, `notebooks/04_demo.ipynb`.
**Ai chờ bạn:** M2 (AJI/PQ cho evaluator), cả nhóm (hình cho báo cáo, slide).
**Bạn chờ ai:** M2 (`UNetEncoder`, N3; checkpoint U-Net đầu tiên, N9 để thử watershed).

### Các bước

**Bước 1 — Attention U-Net (M4-01, hạn N5)**
1. `AttentionGate(g_channels, x_channels, inter_channels)`:
   `W_g = Conv1x1(g→inter)`, `W_x = Conv1x1(x→inter)`, `psi = Conv1x1(inter→1)`;
   `alpha = sigmoid(psi(relu(W_g(up(g)) + W_x(x))))`; trả `x * alpha`.
2. `AttentionUNet`: giống U-Net của M2, nhưng trước khi ghép skip thì cho skip đi qua
   `AttentionGate(g=đặc trưng decoder tầng dưới, x=skip)`. Lưu các `alpha` vào `self.last_attention`.
3. Kiểm tra: `pytest tests/test_models.py -k attention -rs`.

**Bước 2 — AJI và PQ (M4-02, M4-03, hạn N7)**
1. Đánh số lại liên tiếp bằng `skimage.segmentation.relabel_sequential`.
2. Tính bảng giao giữa mọi cặp (GT, pred) một lần (ví dụ qua `np.bincount` trên
   `gt * (n_pred + 1) + pred`) để tránh vòng lặp chậm.
3. **AJI** (Kumar 2017): mỗi nhân GT chọn nhân dự đoán có IoU lớn nhất; cộng giao vào tử số, hợp vào
   mẫu số; cộng thêm diện tích các nhân dự đoán không được chọn vào mẫu số.
4. **PQ** (Kirillov 2019): cặp có IoU > 0,5 là TP (ghép duy nhất); `DQ = TP / (TP + 0.5 FP + 0.5 FN)`,
   `SQ` = IoU trung bình các cặp TP, `PQ = DQ * SQ`.
5. Kiểm tra: `pytest tests/test_metrics.py -rs`; đối chiếu với `get_fast_aji`, `get_fast_pq` của
   HoVer-Net trên 1–2 ảnh và ghi vào báo cáo.

**Bước 3 — Hình ảnh (M4-04, M4-05, hạn N10–N12)**
1. Màu đã quy định trong `COLORS` (`overlay.py`) — dùng thống nhất cho mọi hình.
2. `overlay_mask`: trộn màu lớp 1, 2 lên ảnh với `alpha`. `overlay_contours`: `find_boundaries` của GT
   (xanh dương) và dự đoán (đỏ). `error_map`: TP trắng, FP đỏ, FN xanh. `side_by_side`: lưới 1xN bằng
   matplotlib.
3. `plots.py`: đọc `metrics.csv` (cột `step, split, key, value`) để vẽ đường học; đọc
   `results/tables/*.csv` để vẽ biểu đồ cột mean ± std và box plot theo cơ quan.

**Bước 4 — Watershed (M4-07, hạn N14; M4-09, hạn N20)**
1. Theo docstring `watershed.py`: foreground = P(lõi) + P(viền) > ngưỡng; marker = thành phần liên
   thông của P(lõi) > ngưỡng (sau opening nhỏ, bỏ marker < `min_marker_size`); năng lượng = −P(lõi);
   `skimage.segmentation.watershed(energy, markers, mask=fg)`; bỏ đối tượng < `min_size`.
2. Kiểm tra: `pytest tests/test_watershed.py -rs`.
3. Dùng checkpoint U-Net đầu tiên, dò lưới nhỏ các ngưỡng trên **tập val** (không bao giờ trên test),
   chọn bộ cho AJI cao nhất, ghi vào `postprocess` trong `configs/base.yaml`.
4. Khi có mô hình tốt nhất: `python scripts/evaluate.py --config configs/experiments/step3_extension/best_watershed.yaml --checkpoint <best.pt> --instance`
   và so sánh với `postprocess.method=cc` (không watershed).

**Bước 5 — TNBC (M4-10, TÙY CHỌN):** tải https://zenodo.org/records/2579118; `convert_tnbc()` (cặp
`Slide_xx` / `GT_xx`, đánh nhãn thành phần liên thông); tạo `data/splits/tnbc_split.json` dạng
`{"all": [...]}`; chạy `evaluate.py --split all` với `best_eval_tnbc.yaml`.

**Bước 6 — Hình cho báo cáo và phân tích lỗi (M4-12, M4-13, hạn N24)**
Chọn 2–3 ảnh tốt nhất và 2–3 ảnh kém nhất theo Dice (từ `per_image`), xuất `side_by_side`
(ảnh | GT | dự đoán | lỗi), bản đồ attention, đường học, biểu đồ cột, Dice theo cơ quan.
Lưu PNG ≤ ~1 MB vào `results/figures/`.

**Bước 7 — Demo (M4-14, TÙY CHỌN):** `scripts/predict.py` theo TODO trong file; hoàn thiện
`notebooks/04_demo.ipynb` (tải ảnh lên → ảnh có mặt nạ tô màu).

### Tài nguyên
- Attention U-Net: Oktay et al., MIDL 2018 — https://arxiv.org/abs/1804.03999
- Panoptic Quality: Kirillov et al., CVPR 2019 — https://arxiv.org/abs/1801.00868
- HoVer-Net (code AJI/PQ tham chiếu, `metrics/stats_utils.py`): https://github.com/vqdang/hover_net
- Watershed trong scikit-image: https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html
- Matplotlib: https://matplotlib.org/stable/users/index.html
- TNBC: https://zenodo.org/records/2579118 — Naylor et al., IEEE TMI 2019

### Lỗi hay gặp
- Tính AJI/PQ bằng vòng lặp lồng nhau trên 1000x1000 → rất chậm. Dùng bảng giao bằng `bincount`.
- Dò ngưỡng watershed trên tập test → vi phạm quy định. Chỉ dùng val.
- Hình mỗi người một bảng màu → báo cáo thiếu thống nhất. Dùng `COLORS`.

---

## M5 — Hàm mất mát + Augmentation

**Vai trò:** cài các hàm mất mát và augmentation; điều phối và quyết định kết quả Bước 1.
**File của bạn:** `src/nucseg/losses/*.py`, `src/nucseg/data/augment.py`, `src/nucseg/data/stain.py`,
`configs/loss/`, `configs/augment/`.
**Ai chờ bạn:** cả nhóm (augmentation + loss trước N7; `BEST.yaml` trước N15).
**Bạn chờ ai:** không ai trong tuần 1 (dùng dữ liệu giả).

### Các bước

**Bước 1 — Cross-Entropy và Dice (M5-01, M5-02, hạn N4)**
1. CE: `F.cross_entropy(logits, target, weight=..., reduction="none")` → nhân với `~ignore` → chia cho
   số pixel không bị bỏ qua. Hỗ trợ `class_weights`, `label_smoothing`.
2. Dice: `p = softmax(logits)`, `y = one_hot(target)`; đặt p, y = 0 ở pixel `ignore`; với mỗi lớp trong
   `classes` (mặc định [1, 2]) tính `(2·Σpy + smooth) / (Σp + Σy + smooth)`; loss = 1 − trung bình.
   `batch_dice=True` cộng trên cả batch, `False` tính theo từng ảnh rồi lấy trung bình.
3. Kiểm tra: `pytest tests/test_losses.py -k "ce or dice" -rs` (có test pixel `ignore` không được ảnh hưởng).

**Bước 2 — Boundary loss và lịch trọng số (M5-03, M5-04, hạn N6)**
1. `signed_distance_map(fg)`: `edt(~fg)` ở ngoài (dương) − `edt(fg)` ở trong (âm), dùng
   `scipy.ndimage.distance_transform_edt`; mặt nạ rỗng → toàn 0.
2. `BoundaryLoss`: `mean(phi * s)` với `s` = xác suất foreground (P lớp 1 + P lớp 2). Tính `phi` trên CPU
   cho từng ảnh trong batch, hoặc thống nhất với M1 tính sẵn trong Dataset (khóa `batch["dist_map"]`).
3. `ComboLoss.current_weight`: `schedule = {type: linear, start, end}` → trọng số tăng tuyến tính
   từ `start` tới `end` theo `self.progress` (0 → 1, trainer cập nhật).
4. Kiểm tra: `pytest tests/test_losses.py -rs`.

**Bước 3 — Augmentation (M5-05, hạn N6)**
1. Hình học (áp dụng **giống nhau** cho ảnh, mask, ignore): lật ngang/dọc, xoay 90°, co giãn nhẹ
   (`scale` [0.9, 1.1]). Mask/ignore dùng nội suy **nearest**.
2. Chỉ cho ảnh: mờ Gaussian (`blur_p`), nhiễu (`noise_p`), `hed_jitter` (đổi sang không gian HED bằng
   `skimage.color.rgb2hed`, nhân/cộng ngẫu nhiên trong `±sigma`, đổi lại bằng `hed2rgb`), HSV jitter.
3. Có thể dùng albumentations (`A.Compose([...], additional_targets={"ignore": "mask"})`) hoặc tự viết
   bằng numpy. Dùng `np.random.default_rng(seed)`.
4. Kiểm tra: `pytest tests/test_augment.py -rs` (giá trị mask vẫn ∈ {0,1,2}, kiểu uint8).

**Bước 4 — Điều phối Bước 1 (M5-06, M5-07, hạn N9–N13)**
1. Ghi phân công vào `docs/compute_budget.md` (theo Phần E của `SETUP_STATUS_AND_TODO.txt`:
   M1–M4 mỗi người 1 cấu hình seed 0, 1; bạn chạy seed 2 của cả 4).
2. Theo dõi `docs/experiment_log.md`, nhắc người chậm; run lỗi thì chạy lại.

**Bước 5 — Chọn loss tốt nhất (M5-08, hạn N14)**
1. Khi đủ 12 run, M2 chạy `scripts/aggregate_results.py` (hoặc bạn chạy) → `summary_step1_loss.md`.
2. Áp dụng tiêu chí `docs/experiment_protocol.md` mục 3: Dice val trung bình cao nhất; nếu chênh lệch
   nhỏ hơn 1 độ lệch chuẩn thì chọn cấu hình đơn giản hơn.
3. Sửa `configs/loss/BEST.yaml` (đổi dòng `_base_` sang file loss được chọn), ghi quyết định vào
   `docs/experiment_log.md`, báo cả nhóm để bắt đầu Bước 2.

**Bước 6 — Macenko (M5-09, TÙY CHỌN)**
Dùng `torchstain` hoặc tự cài theo Macenko 2009; **chỉ fit trên ảnh train**; lưu tham chiếu bằng
`MacenkoNormalizer.save`; chạy `best_macenko.yaml` và so sánh với không chuẩn hóa.

### Tài nguyên
- Dice loss (V-Net): Milletari et al., 3DV 2016 — https://arxiv.org/abs/1606.04797
- Boundary loss: Kervadec et al., MIDL 2019 — https://arxiv.org/abs/1812.07032 ; code: https://github.com/LIVIAETS/boundary-loss
- Augmentation và chuẩn hóa màu: Tellez et al., MedIA 2019 — https://arxiv.org/abs/1902.06543
- albumentations: https://albumentations.ai/docs/
- torchstain: https://github.com/EIDOSLAB/torchstain
- `scipy.ndimage.distance_transform_edt`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html
- `skimage.color.rgb2hed`: https://scikit-image.org/docs/stable/api/skimage.color.html

### Lỗi hay gặp
- Nội suy bilinear trên mask → xuất hiện nhãn lạ (ví dụ 1,5). Luôn nearest cho nhãn.
- Dice loss bằng NaN khi batch không có nhân → luôn có `smooth`.
- Boundary loss dùng một mình hoặc trọng số lớn ngay từ đầu → huấn luyện mất ổn định. Luôn kết hợp
  CE + Dice và tăng dần trọng số.
- Fit Macenko trên ảnh val/test → rò rỉ dữ liệu.

---

## Phụ lục — Tài nguyên chung

| Chủ đề | Tài nguyên |
|---|---|
| Kế hoạch, quy tắc | `docs/KE_HOACH_DU_AN_PHAN_DOAN_NHAN_TE_BAO.txt`, `docs/experiment_protocol.md` |
| Dữ liệu | `docs/data_card.md`, `data/README.md` |
| Colab, Drive | `docs/colab_guide.md`, `notebooks/00_colab_quickstart.ipynb` |
| Git, GitHub | `docs/HUONG_DAN_GITHUB.md`, `CONTRIBUTING.md` |
| Quy ước code | `docs/coding_conventions.md` |
| Tài liệu tham khảo | `docs/references.md`, `report/references.bib` |
| PyTorch | https://pytorch.org/tutorials/ |
| scikit-image | https://scikit-image.org/docs/stable/ |
| Bài giảng môn học | thư mục bài giảng L1–L5 (ConvNet, huấn luyện mạng nơ-ron) |

**Khi bị vướng quá nửa ngày:** nhắn nhóm kèm lệnh đã chạy, thông báo lỗi đầy đủ, commit đang dùng.
Tạo Issue loại "Báo lỗi" nếu lỗi ảnh hưởng người khác.
