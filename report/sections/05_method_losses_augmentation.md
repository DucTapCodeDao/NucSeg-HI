# Hàm mất mát, augmentation, Macenko

> Người viết: M5

- [x] Dàn ý
- [ ] Bản nháp (phần phương pháp đã xong; còn chờ kết quả Bước 1 ở mục 5.4)
- [ ] Đã review chéo

## 5.1. Hàm mất mát

Mô hình trả logits cho ba lớp: nền (0), lõi nhân (1) và viền nhân (2). Ký hiệu $p_c(x)$ là xác suất softmax
của lớp $c$ tại pixel $x$, $y_c(x)$ là nhãn one-hot, $\Omega$ là tập pixel hợp lệ. Pixel thuộc vùng `ignore`
bị loại khỏi $\Omega$ trong mọi hàm mất mát, nên không đóng góp vào giá trị lẫn gradient.

Bước 1 so sánh bốn cấu hình trên cùng một U-Net:

| Cấu hình | Công thức |
|---|---|
| CE | $L_{CE}$ |
| Dice | $L_{Dice}$ |
| CE + Dice | $L_{CE} + L_{Dice}$ |
| CE + Dice + Boundary | $L_{CE} + L_{Dice} + \lambda(t)\,L_B$ |

### Cross-Entropy

$$L_{CE} = -\frac{1}{|\Omega|}\sum_{x\in\Omega}\sum_{c} y_c(x)\log p_c(x)$$

CE xét từng pixel độc lập, gradient ổn định. Hạn chế là pixel nền chiếm đa số nên đóng góp phần lớn giá trị
mất mát. Chúng tôi không dùng trọng số lớp trong thí nghiệm chính.

### Dice

$$L_{Dice} = 1 - \frac{1}{|C|}\sum_{c\in C}\frac{2\sum_{x} p_c(x)\,y_c(x) + s}{\sum_{x} p_c(x) + \sum_{x} y_c(x) + s},
\qquad C=\{1,2\},\; s=1$$

Dice loss (Milletari et al., V-Net, 3DV 2016) đo trực tiếp độ chồng lấp nên ít nhạy với mất cân bằng lớp. Các lựa chọn cài đặt:

- **Bỏ lớp nền** khỏi trung bình, vì nền chiếm phần lớn diện tích và dễ dự đoán, làm giá trị Dice cao giả tạo.
- **Cộng trên cả batch** trước khi chia. Nếu tính theo từng ảnh, crop không có nhân cho loss gần 1 dù mô hình
  chỉ dự đoán vài pixel dương, gây nhiễu.
- **Hằng số làm trơn** $s=1$ tránh phép chia 0/0 khi một lớp vắng mặt.

### Boundary

Boundary loss [@kervadec2019boundary] dùng khoảng cách tới biên thay cho diện tích vùng:

$$L_B = \frac{1}{|\Omega|}\sum_{x\in\Omega}\phi_G(x)\,s(x), \qquad s(x) = p_1(x) + p_2(x)$$

$\phi_G$ là bản đồ khoảng cách có dấu của nhãn, tính bằng pixel: âm trong nhân, dương ngoài nhân. Dự đoán dương
càng xa nhân thật càng bị phạt nặng. Giá trị $L_B$ có thể âm khi dự đoán tốt. Nếu crop không chứa nhân thì
$\phi_G = 0$.

Vì $\phi_G$ tính bằng pixel, $L_B$ có thể lớn hơn CE và Dice nhiều lần khi mô hình chưa học được gì. Do đó $L_B$ không được dùng
một mình, và trọng số tăng tuyến tính theo tiến độ huấn luyện $t\in[0,1]$:

$$\lambda(t) = \lambda_0 + (\lambda_1 - \lambda_0)\,t, \qquad \lambda_0 = 0{,}01,\; \lambda_1 = 1{,}0$$

$\lambda_1$ được chọn bằng một lần chạy thử riêng (3.000 bước, một seed không thuộc thí nghiệm chính) với
$\lambda_1 \in \{1{,}0;\ 0{,}1;\ 0{,}01\}$. Quy tắc đặt trước khi xem kết quả: lấy giá trị lớn nhất mà Dice validation cuối không thấp
hơn đỉnh của chính lần chạy đó và không thấp hơn CE + Dice quá 0,02. Dice validation cuối lần lượt là 0,8364; 0,8374; 0,8373, so
với 0,8369 của CE + Dice, nên $\lambda_1 = 1{,}0$ được giữ. Chênh lệch giữa các mức rất nhỏ và chỉ đo trên một seed, nên kết quả này
chỉ cho thấy $\lambda_1 = 1{,}0$ không làm giảm Dice, không chứng minh đây là giá trị tốt nhất.

## 5.2. Tăng cường dữ liệu

Tập huấn luyện chỉ có 30 ảnh, nên tăng cường dữ liệu được áp dụng ngẫu nhiên cho mỗi crop 256x256. Mọi thí
nghiệm ở Bước 1 và Bước 2 dùng cùng một cấu hình (`configs/augment/default.yaml`).

| Phép biến đổi | Tham số | Áp dụng cho |
|---|---|---|
| Lật ngang, lật dọc | mỗi phép xác suất 0,5 | ảnh, nhãn, `ignore` |
| Xoay bội số của 90° | đều trên {0°, 90°, 180°, 270°} | ảnh, nhãn, `ignore` |
| Co giãn, rồi cắt hoặc đệm phản chiếu về 256x256 | xác suất 0,5; hệ số 0,9–1,1 | ảnh, nhãn, `ignore` |
| Nhiễu màu nhuộm trong không gian HED | $\sigma = 0{,}01$, luôn áp dụng | ảnh |
| Nhiễu HSV | sắc độ ±5% vòng màu, bão hòa ±10%, độ sáng ±10%, luôn áp dụng | ảnh |
| Làm mờ Gauss | xác suất 0,2; $\sigma \in [0{,}5; 1{,}5]$ px | ảnh |
| Nhiễu Gauss | xác suất 0,2; độ lệch chuẩn 1–3% thang 255 | ảnh |

Nhãn luôn dùng nội suy láng giềng gần nhất để không sinh ra giá trị lớp không tồn tại; ảnh dùng nội suy song
tuyến tính.

**Nhiễu HED.** Màu của ảnh H&E thay đổi theo phòng thí nghiệm và máy quét. Theo hướng của Tellez et al.
[@tellez2019stain], ảnh được tách sang ba kênh Hematoxylin, Eosin, DAB; mỗi kênh $k$ được biến đổi
$x'_k = x_k(1+a_k) + b_k$ với $a_k, b_k \sim U(-\sigma, \sigma)$, rồi đổi ngược về RGB. Trong thang đo của
scikit-image, giá trị các kênh này rất nhỏ nên $\sigma$ phải chọn tương ứng. Trên sáu crop MoNuSeg,
$\sigma = 0{,}03$ làm màu lệch trung bình khoảng 31 mức xám, còn $\sigma = 0{,}01$ lệch khoảng 11 mức xám;
chúng tôi chọn 0,01.

<!-- TODO(M5): hai con số này đo trên crop cắt từ results/figures/sanity_batch.png; đo lại trên ảnh train gốc. -->

## 5.3. Chuẩn hóa màu Macenko (thí nghiệm tùy chọn)

Trái với tăng cường màu, chuẩn hóa màu đưa mọi ảnh về cùng một kiểu nhuộm. Phương pháp Macenko
[@macenko2009] gồm các bước:

1. Đổi ảnh sang mật độ quang $OD = -\log\frac{I+1}{I_0}$ với $I_0 = 240$; bỏ pixel gần trắng (có kênh với $OD < 0{,}15$).
2. Chiếu các pixel mô lên mặt phẳng tạo bởi hai hướng chính của $OD$.
3. Lấy phân vị 1% và 99% của góc trong mặt phẳng này làm hai vector màu nhuộm Hematoxylin và Eosin.
4. Tính nồng độ từng chất nhuộm bằng bình phương tối thiểu, co giãn phân vị 99% về giá trị tham chiếu, rồi dựng
   lại ảnh bằng vector màu tham chiếu.

Tham chiếu là trung vị các ước lượng trên từng ảnh **huấn luyện**, không dùng ảnh validation hay test, để tránh rò
rỉ dữ liệu. Ảnh có quá ít mô hoặc chỉ có một màu nhuộm được giữ nguyên.

<!-- TODO(M5): kết quả có/không Macenko (best_macenko.yaml) nếu còn GPU; nếu không chạy thì bỏ mục 5.3. -->

## 5.4. Kết quả Bước 1 và lựa chọn hàm mất mát

<!-- TODO(M5): điền từ results/tables/summary_step1_loss.md khi đủ 12 run. -->

| Hàm mất mát | Dice val (mean ± std) | IoU val (mean ± std) |
|---|---|---|
| CE | chưa có | chưa có |
| Dice | chưa có | chưa có |
| CE + Dice | chưa có | chưa có |
| CE + Dice + Boundary | chưa có | chưa có |

Tiêu chí chọn được chốt trước khi chạy: Dice validation trung bình qua ba seed cao nhất; nếu chênh lệch nhỏ hơn một độ lệch
chuẩn thì chọn cấu hình đơn giản hơn (CE + Dice) và ghi nhận không có khác biệt có ý nghĩa.
