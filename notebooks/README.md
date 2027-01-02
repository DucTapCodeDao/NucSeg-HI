# Notebooks

| Notebook | Mục đích | Người phụ trách |
|---|---|---|
| 00_colab_quickstart | Thiết lập Colab, chạy test, chạy thí nghiệm | M2 |
| 01_data_exploration | Khám phá dữ liệu, hình QC | M1, M3 |
| 02_sanity_check_batch | Mốc tuần 2: batch ảnh + mặt nạ khớp | M1, M2 |
| 03_results_analysis | Bảng, biểu đồ, phân tích lỗi | cả nhóm, M4 |
| 04_demo | Demo tải ảnh lên → mặt nạ tô màu | M4 |
| M3_10_Colab | So sánh U-Net và U-Net++ theo diện tích nhân trên validation MoNuSeg | M3 |

Quy tắc: logic dùng lại phải nằm trong `src/nucseg/`; notebook chỉ gọi hàm. Output bị xóa khi commit
(nbstripout). Thay `DucTapCodeDao` trong cell clone bằng tài khoản GitHub thật của nhóm.
