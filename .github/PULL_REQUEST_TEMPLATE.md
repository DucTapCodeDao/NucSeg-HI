## Mục tiêu
<!-- PR này làm gì? Liên kết issue: Closes #... -->
Mã việc (CHECKLIST.md): <!-- ví dụ M1-03 -->

## Thay đổi chính
-

## Cách kiểm tra
- [ ] `ruff check src scripts tests` sạch
- [ ] `pytest` xanh; test liên quan đã chạy (không còn SKIP vì `TODO`):
- [ ] Đã đánh dấu `[x]` mã việc trong `CHECKLIST.md` (chỉ ô Xong, không căn lại bảng)
- [ ] Đã chạy thử trên dữ liệu thật / Colab (nếu liên quan): <!-- dán số liệu, ảnh -->

## Ảnh hưởng tới người khác
- [ ] Không đổi interface chung (Dataset dict, model output, loss signature, config key)
- [ ] Có đổi → đã báo nhóm và cập nhật docstring + test

## Thí nghiệm (nếu là PR `exp/`)
- Config: `configs/experiments/...`
- Seeds: 0, 1, 2 — commit: `...`
- Kết quả (val): Dice = ... ± ..., IoU = ... ± ...
- Đã ghi vào `docs/experiment_log.md`: [ ]
