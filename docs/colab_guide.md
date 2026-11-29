# Hướng dẫn Google Colab

1. Một người tạo thư mục `NucSeg-HI` trên Google Drive, chia sẻ quyền Editor cho cả nhóm.
   Mỗi người: chuột phải → *Organize → Add shortcut* vào `MyDrive/`.
2. Cấu trúc trên Drive:
   ```
   MyDrive/NucSeg-HI/
   ├── data/raw/...           # bản gốc tải 1 lần (M1, M3)
   ├── data/processed/...     # sau prepare_*.py
   └── outputs/<exp>/seed<k>/ # checkpoint, metrics.csv, summary.json
   ```
3. Notebook: mở `notebooks/00_colab_quickstart.ipynb` (Runtime → GPU T4).
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   !git clone https://github.com/DucTapCodeDao/NucSeg-HI.git
   %cd NucSeg-HI
   !bash scripts/colab_setup.sh
   ```
4. Repo private → clone bằng Personal Access Token (fine-grained, chỉ repo này):
   lưu token trong **Colab Secrets** (biểu tượng chìa khóa), KHÔNG dán vào notebook.
5. Bị ngắt phiên: chạy lại các cell trên rồi
   `!python scripts/train.py --config ... --seeds K --resume outputs/<exp>/seedK/checkpoints/last.pt`.
6. Kaggle (dự phòng): upload `data/processed` thành Kaggle Dataset (private), bật GPU,
   các lệnh giữ nguyên, đổi `DRIVE_ROOT`.
