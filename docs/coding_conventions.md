# Quy ước code

- **Ngôn ngữ**: code, tên biến, docstring bằng tiếng Anh; tài liệu/báo cáo tiếng Việt.
- **Format**: `ruff format` (dòng 100), import sắp bởi ruff. Pre-commit chạy tự động.
- **Tên**: `snake_case` cho hàm/biến, `PascalCase` cho class, hằng `UPPER_CASE`.
- **Kiểu dữ liệu ảnh**: trong numpy `HxWxC` uint8; trong torch `CxHxW` float32. Mặt nạ: int64 trong torch.
- **Lớp**: 0 nền, 1 lõi, 2 viền — dùng hằng trong `nucseg.data.targets`, không viết số trần.
- **Model** trả logits (không softmax). **Loss** nhận `(logits, target, ignore=None, batch=None)`.
- **Ngẫu nhiên**: luôn qua `cfg.seed` / `np.random.default_rng(seed)`; không gọi `random` toàn cục trong thư viện.
- **Đường dẫn**: `pathlib.Path`, lấy gốc từ config (`paths.data_root`), không hard-code `/content/...`.
- **Stub**: hàm chưa làm dùng `raise todo("Mx", "mô tả")`. Xong thì xóa dòng đó.
- **Test**: mỗi hàm thuần (không cần GPU/dữ liệu thật) phải có test nhỏ trong `tests/`.
  Test cần dữ liệu thật đánh dấu `@pytest.mark.data`.
- **Trích nguồn**: code tham khảo từ repo khác → ghi link + giấy phép trong docstring và báo cáo.
