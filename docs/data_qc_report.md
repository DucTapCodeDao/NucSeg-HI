# Báo cáo kiểm tra dữ liệu (sản phẩm bàn giao #2)

> TODO(M1 cho MoNuSeg/TNBC, M3 cho NuInsSeg). Sinh số liệu bằng
> `python scripts/data_qc_report.py --dataset <name>` rồi tóm tắt tại đây.

## MoNuSeg
| Tập | Số ảnh | Số nhân | Tỷ lệ foreground | Diện tích nhân TB (px) | Nhân < 30 px | Nhân chạm nhau |
|---|---|---|---|---|---|---|
| train (24) | | | | | | |
| val (6) | | | | | | |
| test (14) | | | (tham chiếu ≈ 21,6 %) | | | |

Theo cơ quan: | cơ quan | số ảnh train/val/test | số nhân | foreground |

### Vấn đề phát hiện
- [ ] Đa giác lệch / tự cắt:
- [ ] Đa giác chồng nhau (cách xử lý):
- [ ] Ảnh có vùng trắng lớn:
- [ ] Khác biệt màu nhuộm giữa bệnh viện (kèm hình):

## NuInsSeg
| Số ảnh | Số nhân | Foreground | % vùng mơ hồ | Số cơ quan |
|---|---|---|---|---|

## TNBC
| Số ảnh | Số nhân (connected components) | Foreground |
|---|---|---|

## Hình minh họa
`results/figures/qc_*.png` (overlay đa giác, histogram diện tích nhân, ảnh màu nhuộm từng bệnh viện).
