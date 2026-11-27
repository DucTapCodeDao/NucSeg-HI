# results/

Được commit (nhẹ, đã chọn lọc):

- `tables/` — `all_runs.csv`, `summary_step1_loss.{csv,md}`, `summary_step2_arch.{csv,md}`,
  `qc_monuseg.csv`, `test_results.csv` (sinh bởi scripts, không sửa tay)
- `figures/` — hình dùng cho báo cáo/slide (PNG ≤ ~1 MB): overlay tốt/lỗi, đường học, biểu đồ
- `TEST_SET_LOCK.json` — bằng chứng tập test chỉ chạy một lần (scripts/run_test_once.py)

Không commit: checkpoint, log thô (nằm trong `outputs/` trên Drive).
