# Phân tích lỗi theo cơ quan, nhân nhỏ/lớn, ảnh minh họa

> Người viết: M4 (hình) + cả nhóm

- [ ] Dàn ý
- [ ] Bản nháp
- [ ] Đã review chéo

## Phát hiện và phân đoạn theo diện tích nhân (M3-10)

Trên 7 ảnh validation MoNuSeg, chúng tôi đếm diện tích từng nhân theo mặt nạ
instance gốc. Hai tam phân vị của 4.291 nhân là 313 và 470 pixel. Các nhân
cùng diện tích thuộc cùng một nhóm nên số lượng mỗi nhóm hơi khác nhau.

| Nhóm | Diện tích (pixel) | Số nhân |
|---|---:|---:|
| Nhỏ | ≤ 313 | 1.442 |
| Vừa | 314–470 | 1.423 |
| Lớn | > 470 | 1.426 |

Một nhân được phát hiện khi IoU với một instance dự đoán lớn hơn 0,5.
Vì các instance trong mỗi mặt nạ không chồng lấn, ngưỡng này đảm bảo
ghép một-một. Tỷ lệ phát hiện là số nhân được ghép chia cho tổng số nhân
thật trong nhóm. Dice trung bình tính trên từng nhân thật, với điểm 0 cho
nhân bị bỏ sót. Do đó Dice giảm có thể do bỏ sót hoặc do đường biên kém
chính xác. Hai chỉ số này không trực tiếp phạt dự đoán thừa không ghép được.

So sánh chính dùng trung bình hai seed 0 và 1 của U-Net và U-Net++ với
CE + Dice. Seed 2 của U-Net++ được báo cáo riêng. Các chỉ số theo nhân
không so sánh trực tiếp được với Dice toàn ảnh trong nhật ký huấn luyện.

### Kết quả trên hai seed chung

| Nhóm | Phát hiện U-Net | Phát hiện U-Net++ | Dice U-Net | Dice U-Net++ |
|---|---:|---:|---:|---:|
| Nhỏ | 57,91% | 59,36% | 0,5048 | 0,5172 |
| Vừa | 60,26% | 60,47% | 0,5291 | 0,5309 |
| Lớn | 61,75% | 61,33% | 0,5330 | 0,5289 |

![Tỷ lệ phát hiện và Dice theo diện tích nhân](../../results/figures/m3_10_comparison.png)

Cả hai mô hình bỏ sót nhiều nhất ở nhóm nhân nhỏ. Trong nhóm này, U-Net++
phát hiện thêm trung bình 21 trên 1.442 nhân mỗi lượt chạy so với U-Net
(+1,46 điểm phần trăm), đồng thời tăng Dice thêm 0,0125. Mức tăng tập trung
ở seed 1 (thêm 41 nhân), trong khi seed 0 chỉ thêm một nhân.

Với nhân vừa, U-Net++ nhỉnh hơn 0,21 điểm phần trăm về tỷ lệ phát hiện.
Với nhân lớn, U-Net nhỉnh hơn 0,42 điểm phần trăm và 0,0041 Dice.
Ở cả hai nhóm này, thứ tự hai mô hình đảo chiều giữa seed 0 và seed 1.
Riêng U-Net++ seed 2 chỉ phát hiện 53,54% nhân nhỏ, thấp hơn cả hai seed
còn lại của cùng mô hình. Với hai seed chung và 7 ảnh validation, chưa đủ
cơ sở kết luận một kiến trúc luôn tốt hơn cho một kích thước nhân cụ thể.

[Notebook Colab](../../notebooks/M3_10_Colab.ipynb) ·
[Kết quả từng seed](../../results/tables/m3_10/per_seed.csv) ·
[Trung bình seed 0 và 1](../../results/tables/m3_10/paired_summary.csv)
