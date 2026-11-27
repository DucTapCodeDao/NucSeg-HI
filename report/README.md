# Báo cáo cuối kỳ

Viết theo từng phần trong `sections/` (Markdown), ghép lại ở tuần 8
(Pandoc → PDF/Word, hoặc chuyển sang LaTeX/Overleaf nếu giảng viên yêu cầu mẫu).
Hình lấy từ `results/figures/` (sao chép bản cuối vào `report/figures/`).
Trích dẫn: `references.bib`.

```bash
pandoc report/sections/*.md --citeproc --bibliography report/references.bib -o report/report.pdf
```
