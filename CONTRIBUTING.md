# Quy trình làm việc nhóm

Hướng dẫn chi tiết từng bước (đẩy repo, nhánh, PR, xung đột): [docs/HUONG_DAN_GITHUB.md](docs/HUONG_DAN_GITHUB.md).

## Nhánh (branch)

- `main`: luôn chạy được, được bảo vệ (không push thẳng, cần PR + 1 review + CI xanh).
- Nhánh làm việc: `<thành-viên>/<loại>/<mã-việc>-<mô-tả-ngắn>` (mã việc trong `CHECKLIST.md`), ví dụ:
  - `m1/feat/M1-03-parse-xml`
  - `m2/feat/M2-07-trainer`
  - `m5/exp/M5-08-chon-loss`
  - `m4/fix/watershed-threshold`
- Loại: `feat` (tính năng), `fix` (sửa lỗi), `exp` (config/kết quả thí nghiệm),
  `docs`, `refactor`, `test`.

## Commit

Dạng `<loại>(<phạm-vi>): <mô tả>` — tiếng Việt hoặc tiếng Anh đều được, nhưng ngắn gọn:

```
feat(data): chuyển XML MoNuSeg sang mặt nạ instance 16-bit
fix(tiling): sửa lệch 1px ở tile cuối
exp(step1): kết quả CE+Dice seed 0-2
```

## Pull request

1. Trước khi mở PR: `ruff check src scripts tests` và `pytest` chạy xanh trên máy/Colab.
2. Điền đủ template PR (mục tiêu, cách kiểm tra, test liên quan).
3. Gắn reviewer theo `.github/CODEOWNERS` (tự động) + ít nhất 1 người khác.
4. PR nhỏ (< ~400 dòng) để review nhanh. Squash merge.
5. Đánh dấu `[x]` mã việc trong `CHECKLIST.md` ngay trong PR đó (quy tắc ở đầu file checklist).
6. Khi cài xong một hàm: **xóa dòng `raise todo(...)`** → test tương ứng sẽ tự chạy thay vì skip.

## Quy ước code

Xem [docs/coding_conventions.md](docs/coding_conventions.md). Tóm tắt:

- Python ≥ 3.9, format bằng `ruff format`, độ dài dòng 100.
- Docstring + type hint cho mọi hàm công khai. Code/docstring tiếng Anh, tài liệu tiếng Việt.
- Không hard-code đường dẫn hay siêu tham số: đưa vào `configs/`.
- Không đổi interface đã ghi trong docstring (dataset trả dict nào, model trả gì, loss nhận gì)
  mà không thông báo cả nhóm — người khác đang phụ thuộc vào nó.
- Notebook: chỉ để khám phá/trình bày; logic dùng lại phải nằm trong `src/nucseg/`.
  Xóa output trước khi commit (`nbstripout` chạy tự động qua pre-commit).

## Thí nghiệm

- Mỗi lần chạy chính thức: ghi vào [docs/experiment_log.md](docs/experiment_log.md)
  (ai chạy, config, seed, commit, Dice val, thời gian, ghi chú).
- Không sửa `configs/base.yaml` cho riêng một mô hình. Muốn đổi → PR, cả nhóm đồng ý.
- Checkpoint + log để trên Google Drive nhóm (`outputs/` là symlink trên Colab).
- Chỉ commit `summary.json` đã tổng hợp qua `results/tables/`, không commit checkpoint.
