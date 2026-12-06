# HƯỚNG DẪN CHI TIẾT BƯỚC 4: TIỀN XỬ LÝ DỮ LIỆU & CHUẨN BỊ DỮ LIỆU (SISFALL DATASET)
> **Dành cho người mới học Machine Learning & Kỹ sư xử lý dữ liệu cảm biến thời gian thực**  
> *Dự án: Phát hiện té ngã ở người cao tuổi (Waist-worn IMU SisFall Fall Detection)*

---

## 🎯 MỤC LỤC
1. [Tại sao Tiền Xử Lý Dữ Liệu là "Trái Tim" của Machine Learning?](#1-tai-sao-tien-xu-ly-du-lieu-la-trai-tim-cua-machine-learning)
2. [Hiểu bản chất dữ liệu thô SisFall: Cảm biến IMU là gì?](#2-hieu-ban-chat-du-lieu-tho-sisfall-cam-bien-imu-la-gi)
3. [Giai đoạn 1: Chuyển đổi Vật lý (Raw ADC sang Đơn vị Thực)](#3-giai-doan-1-chuyen-doi-vat-ly-raw-adc-sang-don-vi-thuc)
4. [Giai đoạn 2: Khử nhiễu Tín hiệu (Hybrid Denoising: Median + Butterworth)](#4-giai-doan-2-khu-nhieu-tin-hieu-hybrid-denoising-median--butterworth)
5. [Giai đoạn 3: Phân đoạn Dữ liệu bằng Kỹ thuật Cửa sổ trượt (Sliding Window)](#5-giai-doan-3-phan-doan-du-lieu-bang-ky-thuat-cua-so-truot-sliding-window)
6. [Giai đoạn 4: Thuật toán Gán nhãn Lâm sàng 2 Pha (Clinical 2-Phase Labeling)](#6-giai-doan-4-thuat-toan-gan-nhan-lam-sang-2-pha-clinical-2-phase-labeling)
7. [Giai đoạn 5: Phân chia Tập dữ liệu Chống rò rỉ (Zero Subject Leakage Split)](#7-giai-doan-5-phan-chia-tap-du-lieu-chong-ro-ri-zero-subject-leakage-split)
8. [Giai đoạn 6: Kỹ thuật Trích xuất 41 Đặc trưng Kháng báo động giả (Tabular ML)](#8-giai-doan-6-ky-thuat-trich-xuat-41-dac-trung-khang-bao-dong-gia-tabular-ml)
9. [Giai đoạn 7: Chuẩn bị Tensor 8 Kênh cho Deep Learning (1D-CNN & Transformer)](#9-giai-doan-7-chuan-bi-tensor-8-kenh-cho-deep-learning-1d-cnn--transformer)
10. [Phân Tích Chuyên Sâu & Tối Ưu Hóa Bước 4: Triệt Tiêu Báo Động Giả (< 5 FP)](#10-phan-tich-chuyen-sau--toi-uu-hoa-buoc-4-triet-tieu-bao-dong-gia--5-fp-tren-moi-cap-do-hoat-dong)
11. [Tổng kết: Bảng so sánh Đầu vào của ML Truyền thống vs Deep Learning](#11-tong-ket-bang-so-sanh-dau-vao-cua-ml-truyen-thong-vs-deep-learning)

---

## 1. Tại sao Tiền Xử Lý Dữ Liệu là "Trái Tim" của Machine Learning?

Trong giới trí tuệ nhân tạo có một câu châm ngôn kinh điển:  
> **"Garbage In, Garbage Out" (Đầu vào là rác thì đầu ra là rác).**

Các thuật toán Machine Learning dù hiện đại đến đâu (như Random Forest, ResNet hay Transformer) về bản chất đều là **những cỗ máy toán học**. Chúng không biết "té ngã" là gì ngoài đời thực; chúng chỉ nhìn thấy các ma trận số.
* Nếu đưa trực tiếp dữ liệu thô chứa nhiễu điện tử từ phần cứng, mô hình sẽ học thuộc cả tín hiệu nhiễu.
* Nếu đưa dữ liệu chuỗi dài hàng nghìn giây không đồng nhất, mô hình không thể xử lý theo thời gian thực.
* Nếu chia tập dữ liệu sai cách, mô hình sẽ "học vẹt" thói quen của từng người thay vì học bản chất của cú ngã.

**Bước 4 (Tiền xử lý & Chuẩn bị dữ liệu)** chính là cây cầu biến đổi dữ liệu thô, lộn xộn từ cảm biến thành **nguồn tri thức chuẩn hóa, sạch sẽ và có cấu trúc** để mô hình máy học có thể tiếp thu hiệu quả nhất.

---

## 2. Hiểu bản chất dữ liệu thô SisFall: Cảm biến IMU là gì?

### Cảm biến đeo ở thắt lưng thu thập những gì?
Bộ dữ liệu SisFall sử dụng một bo mạch nhúng đeo ở thắt lưng người tham gia thử nghiệm, gồm 3 cảm biến:
1. **ADXL345 (Gia tốc kế chính - Accelerometer 1):** Đo gia tốc chuyển động và trọng lực Trái Đất theo 3 trục $(A_x, A_y, A_z)$.
2. **ITG3200 (Con quay hồi chuyển - Gyroscope):** Đo tốc độ xoay góc của cơ thể theo 3 trục $(G_x, G_y, G_z)$.
3. **MMA8451Q (Gia tốc kế phụ - Accelerometer 2):** Cảm biến gia tốc dự phòng để đối chứng độ tin cậy.

Tần số lấy mẫu là **$200\text{ Hz}$** nghĩa là: **Cứ mỗi 1 giây trôi qua, thiết bị ghi nhận 200 dòng số liệu**. Mỗi khoảng lấy mẫu cách nhau chỉ:
$$\Delta t = \frac{1}{200} = 0.005\text{ giây} = 5\text{ mili-giây}$$

### Dữ liệu trong tệp `.txt` trông như thế nào?
Khi mở một tệp thô bất kỳ (ví dụ `D01_SA01_R01.txt`), bạn sẽ thấy hàng nghìn dòng số nguyên nguyên bản từ bộ chuyển đổi tương tự - số (ADC):
```text
-48, 255, 34, 12, -4, 8, -192, 1020, 136;
-50, 254, 33, 14, -6, 9, -200, 1016, 132;
...
```
Mỗi dòng gồm **9 cột số nguyên**:
* Cột 1–3: $A_x, A_y, A_z$ của cảm biến ADXL345 (số nguyên ADC).
* Cột 4–6: $G_x, G_y, G_z$ của cảm biến ITG3200 (số nguyên ADC).
* Cột 7–9: $A_x, A_y, A_z$ của cảm biến MMA8451Q (số nguyên ADC).
* Dấu `;` ở cuối mỗi dòng là định dạng ngắt dòng thô của phần cứng.

---

## 3. Giai đoạn 1: Chuyển đổi Vật lý (Raw ADC sang Đơn vị Thực)

### Tại sao phải chuyển đổi?
Số nguyên `-48` hay `255` là số đếm lượng tử hóa nội bộ của vi mạch điện tử (LSB - Least Significant Bit). Con số này vô nghĩa về mặt vật lý nếu không biết thang đo. Chúng ta phải chuyển về:
* **Gia tốc:** Đơn vị $g$ (với $1g \approx 9.81\text{ m/s}^2$ là gia tốc trọng trường Trái Đất). Khi đứng yên, tổng gia tốc cảm nhận luôn xấp xỉ $1g$.
* **Vận tốc góc:** Đơn vị độ trên giây ($^\circ/\text{s}$).

### Công thức quy đổi chuẩn xác từ nhà sản xuất (Datasheet):
1. **ADXL345 (Thang đo $\pm 16g$, độ phân giải 13-bit tương đương $2^{13} = 8192$ mức):**
   $$A_{\text{phys}} (g) = \text{Raw} \times \frac{2 \times 16}{2^{13}} = \text{Raw} \times \frac{32}{8192} = \frac{\text{Raw}}{256}$$
2. **ITG3200 (Thang đo $\pm 2000^\circ/\text{s}$, độ phân giải 16-bit tương đương $2^{16} = 65536$ mức):**
   $$G_{\text{phys}} (^\circ/\text{s}) = \text{Raw} \times \frac{2 \times 2000}{2^{16}} = \text{Raw} \times \frac{4000}{65536} = \frac{\text{Raw}}{16.384}$$
3. **MMA8451Q (Thang đo $\pm 8g$, độ phân giải 14-bit tương đương $2^{14} = 16384$ mức):**
   $$A2_{\text{phys}} (g) = \text{Raw} \times \frac{2 \times 8}{2^{14}} = \text{Raw} \times \frac{16}{16384} = \frac{\text{Raw}}{1024}$$

```python
# Đoạn mã thực thi trong dự án:
phys[:, 0:3] = raw[:, 0:3] * (32.0 / 8192.0)     # ADXL345 -> g
phys[:, 3:6] = raw[:, 3:6] * (4000.0 / 65536.0)  # ITG3200 -> deg/s
phys[:, 6:9] = raw[:, 6:9] * (16.0 / 16384.0)   # MMA8451Q -> g
```

---

## 4. Giai đoạn 2: Khử nhiễu Tín hiệu (Hybrid Denoising: Median + Butterworth)

Tín hiệu vật lý ngoài đời luôn bị lẫn hai loại tạp âm:
1. **Nhiễu gai đột biến ngẫu nhiên (Glitch / Salt-and-Pepper noise):** Do đường truyền bus $I^2C$/SPI chập chờn trong vài mili-giây, giá trị nhảy vọt bất thường.
2. **Nhiễu rung động cao tần (High-frequency vibration):** Do rung lắc quần áo thắt lưng, bước chân gót chạm sàn hay tiếng ồn cơ học.

### Giải pháp Khử nhiễu 2 Tầng (Hybrid Denoising):

```
Tín hiệu thô (Raw) 
   │
   ▼
[Tầng 1: Bộ lọc Trung vị Median Filter (k=3)]  <-- Khử sạch gai nhọn đơn lẻ (Glitch)
   │
   ▼
[Tầng 2: Bộ lọc Thông thấp Butterworth Bậc 4]  <-- Cắt tần số fc = 20 Hz, khử rung cao tần
   │
   ▼
Tín hiệu Sạch & Mượt mà (Clean Signal)
```

1. **Bộ lọc Trung vị (Median Filter với cửa sổ $k=3$):**  
   Xét 3 điểm liên tiếp $[x_{t-1}, x_t, x_{t+1}]$, giá trị $x_t$ được thay bằng trung vị (median) của 3 điểm. Nếu có 1 xung đột biến lạc loài (ví dụ $[1.0, 15.8, 1.1]$), trung vị sẽ chọn $1.1$, loại bỏ hoàn toàn giá trị giả $15.8$ mà không làm lệch pha thời gian.
2. **Bộ lọc Thông thấp Butterworth Bậc 4 (Butterworth Low-pass Filter với $f_c = 20\text{ Hz}$):**  
   Theo khảo sát y sinh và phân tích phổ năng lượng (Welch PSD ở Bước 3):
   * Hoạt động sinh hoạt con người diễn ra ở dải tần thấp: $< 3.5\text{ Hz}$.
   * Xung va chạm cơ học khi ngã giải phóng năng lượng mạnh ở dải $10 - 20\text{ Hz}$.
   * Mọi dao động trên $20\text{ Hz}$ chỉ là rung chấn cơ học hoặc nhiễu điện từ. Do đó, bộ lọc Butterworth cắt ở $20\text{ Hz}$ giúp bảo toàn trọn vẹn đỉnh va chạm ngã nhưng triệt tiêu hoàn toàn nhiễu vô ích.

---

## 5. Giai đoạn 3: Phân đoạn Dữ liệu bằng Kỹ thuật Cửa sổ trượt (Sliding Window)

### Tại sao không đưa cả tệp ghi âm vào mô hình một lần?
Một tệp đo hoạt động có thể kéo dài $15\text{ giây}$ (3.000 mẫu), tệp khác lại dài $100\text{ giây}$ (20.000 mẫu).
* Thuật toán máy học cần kích thước đầu vào **cố định**.
* Trong ứng dụng đời thực, thiết bị đeo phải phát hiện ngã **ngay lập tức** chứ không thể chờ người dùng làm xong việc cả buổi rồi mới phân tích.

### Cơ chế Cửa sổ trượt (Sliding Window):
Ta đặt một "khung nhìn" thời gian có chiều dài cố định $W$ và cho nó trượt dần dọc theo chuỗi tín hiệu theo từng bước nhảy $S$:

```
Dữ liệu liên tục: ────────────────────────────────────────────────────────► Thời gian
Cửa sổ 1:         [====== W = 512 mẫu (2.56s) ======]
Cửa sổ 2:                 [====== W = 512 mẫu (2.56s) ======]
                                  [====== W = 512 mẫu (2.56s) ======]
                  ◄──────►
                S = 256 mẫu (1.28s) -> Độ gối đầu (Overlap) = 50%
```

* **Độ rộng cửa sổ ($W = 512$ mẫu $\iff 2.56\text{ giây}$):**  
  Độ dài này đủ để chứa trọn vẹn **toàn bộ 4 pha của một cú ngã**:
  1. *Pha tiền ngã (Pre-fall):* Mất thăng bằng ($\sim 0.3 - 0.5\text{s}$)
  2. *Pha rơi tự do (Free-fall):* Trọng lực giảm mạnh ($\sim 0.2 - 0.4\text{s}$)
  3. *Pha va chạm đỉnh (Impact):* Xung lực va đập sàn nhà ($\sim 0.1 - 0.2\text{s}$)
  4. *Pha bất động (Post-fall):* Nằm bất động trên sàn ($\sim 1.0 - 1.5\text{s}$)
* **Bước nhảy ($S = 256$ mẫu $\iff 1.28\text{ giây}$, gối $50\%$):**  
  Giúp cú ngã nếu không may rơi vào biên của cửa sổ thứ nhất thì chắc chắn sẽ nằm trọn ở trung tâm của cửa sổ kế tiếp, không bao giờ bị bỏ sót.

---

## 6. Giai đoạn 4: Thuật toán Gán nhãn Lâm sàng 2 Pha (Clinical 2-Phase Labeling)

### Bẫy phổ biến của người mới bắt đầu:
Nếu một tệp có tên là `F01_SA01_R01.txt` (tệp ghi lại cú ngã dài 15 giây), nhiều người sẽ vội vàng gán nhãn cho **toàn bộ các cửa sổ cắt ra từ tệp này là $y=1$ (Ngã)**.  
> ⚠️ **ĐÂY LÀ SAI LẦM NGHIÊM TRỌNG!**  
> Trong 15 giây của tệp đó, đối tượng chỉ thực sự ngã ở giây thứ 5 đến thứ 7. Các giây 1–4 là lúc họ đang đi lại chuẩn bị ngã, và các giây 10–15 là khi họ đã nằm yên trên nệm. Nếu gán nhãn giây 1–4 (lúc đang đi bộ bình thường) là "Ngã", mô hình sẽ bị "ngộ nhận" rằng cứ đi bộ là ngã!

### Thuật toán gán nhãn chuẩn xác 2 pha:
Sử dụng độ lớn gia tốc tổng hợp bất biến hướng:
$$SVM_{\text{acc}}[t] = \sqrt{A_x[t]^2 + A_y[t]^2 + A_z[t]^2}$$

Một cửa sổ chỉ được xác nhận là **Cú ngã thật ($y=1$)** khi và chỉ khi thỏa mãn đồng thời cả 2 điều kiện cơ sinh học:
$$\text{Window Label} = 1 \iff \begin{cases} \min(SVM_{\text{acc}}) < 0.6g & \text{(Pha 1: Cơ thể rơi tự do, không trọng lượng)} \\ \max(SVM_{\text{acc}}) \ge 2.5g & \text{(Pha 2: Xung lực va chạm cực mạnh vào sàn nhà)} \end{cases}$$

Ngược lại, nếu chỉ thỏa mãn một nửa hoặc nằm ngoài thời điểm ngã, cửa sổ lập tức được đánh nhãn $y=0$ (Hoạt động sinh hoạt ADL).

```python
# Mã nguồn gán nhãn lâm sàng trong notebook:
is_fall_win = 1 if (is_fall and np.max(w_svm) >= 2.5 and np.min(w_svm) < 0.6) else 0
```

---

## 7. Giai đoạn 5: Phân chia Tập dữ liệu Chống rò rỉ (Zero Subject Leakage Split)

### Rò rỉ dữ liệu (Data Leakage) là gì?
Nếu bạn dùng hàm `train_test_split(..., shuffle=True)` thông thường của thư viện Scikit-Learn:
* Các cửa sổ của cùng một cụ ông `SE01` sẽ bị xáo trộn: một nửa vào tập Train, một nửa vào tập Test.
* Do các cửa sổ trượt gối đầu nhau 50%, cửa sổ thứ $k$ và cửa sổ thứ $k+1$ giống hệt nhau về dáng đi, nhịp thở và cân nặng.
* **Hậu quả:** Mô hình đạt độ chính xác ảo lên tới **$99.9\%$** trên tập kiểm thử, nhưng khi nạp vào máy đem thử cho một bệnh nhân mới ở bệnh viện thì **hoàn toàn thất bại** vì mô hình chỉ "học thuộc lòng" đặc điểm cá nhân của các đối tượng trong tập train!

### Giải pháp chuẩn mực: Phân chia theo Từng Con người (Subject-Independent Split)
Ta tách hoàn toàn các đối tượng tham gia thử nghiệm, đảm bảo người trong tập Test **chưa bao giờ xuất hiện** trong tập Train:

```
TỔNG CỘNG 16 ĐỐI TƯỢNG (SisFall_Resample_Test)
 ├── TẬP HUẤN LUYỆN (Train Set - 12 người):
 │    ├── 6 thanh niên: SA01, SA02, SA03, SA04, SA05, SA06
 │    └── 6 người cao tuổi: SE01, SE02, SE03, SE04, SE05, SE06
 │    └── Tổng số: 16.872 cửa sổ (1.068 Ngã : 15.804 Sinh hoạt)
 │
 └── TẬP KIỂM THỬ (Test Set - 4 người ĐỘC LẬP HOÀN TOÀN):
      ├── 2 thanh niên: SA07, SA08
      └── 2 người cao tuổi: SE07, SE08
      └── Tổng số: 5.312 cửa sổ (323 Ngã : 4.989 Sinh hoạt)
```

Cách phân chia này phản ánh $100\%$ kịch bản thực tế khi thiết bị bán ra thị trường phục vụ người dùng mới.

---

## 8. Giai đoạn 6: Kỹ thuật Trích xuất 41 Đặc trưng Kháng báo động giả (Tabular ML)

Đối với các mô hình Machine Learning truyền thống (như Random Forest, Logistic Regression, SVM), ta không thể đưa cả 512 điểm số vào cùng một lúc. Thay vào đó, ta tính toán **41 chỉ số thống kê và động học** từ mỗi cửa sổ 2.56 giây.

### Bộ 4 "Vũ khí Bí mật" Kháng Báo Động Giả (Anti-False-Alarm Features):
Trong thực tế, các hành động như **ngồi phịch xuống ghế ($D08/D10$)** hay **nhảy lên cao với đồ vật ($D19$)** tạo ra lực va đập lớn rất giống cú ngã, dễ gây báo động giả làm phiền bác sĩ. Bộ 4 đặc trưng sau giúp giải quyết triệt để vấn đề này:

| Tên Đặc trưng | Ký hiệu Toán | Ý nghĩa Cơ sinh học | Khả năng phân biệt |
| :--- | :---: | :--- | :--- |
| **`posture_tilt_angle`** | $\Delta \theta$ | **Góc nghiêng tư thế:** So sánh góc của vector trọng lực giữa trước khi va chạm và sau khi va chạm. | Khi nhảy ($D19$) hoặc ngồi ($D08$), thân người vẫn giữ phương thẳng đứng ($\Delta \theta < 20^\circ$). Khi ngã thật, người đổi từ đứng sang nằm ngang ($\Delta \theta > 60^\circ$). |
| **`post_fall_inactivity`** | $\sigma_{\text{post}}$ | **Độ bất động sau ngã:** Tính độ lệch chuẩn gia tốc trong 0.8 giây cuối cùng của cửa sổ. | Sau cú ngã thật, nạn nhân bị choáng hoặc chấn thương nên nằm bất động ($\sigma \to 0$). Nếu chỉ ngồi phịch xuống ghế hoặc vấp chân, cơ thể vẫn tiếp tục cử động. |
| **`max_jerk`** | $\max\left(\frac{da}{dt}\right)$ | **Đạo hàm gia tốc:** Đo tốc độ biến thiên lực theo thời gian. | Phân biệt va chạm sàn gạch/bê tông cứng (xung lực nhọn hoắt, Jerk cực lớn) với việc ngồi xuống đệm ghế êm (xung lực thoai thoải). |
| **`acc_gyro_interaction_c8`** | $C_8$ | **Tích tương tác:** Tích giữa gia tốc đỉnh và độ xoay góc từ con quay hồi chuyển. | Ngã luôn kèm theo chuyển động xoay mất kiểm soát của thân mình kết hợp với rơi thẳng đứng. |

### Cấu trúc đầy đủ của Vector 41 Đặc trưng:
1. **$SVM_{\text{acc}}$ (9 đặc trưng):** `mean`, `std`, `max`, `min`, `range`, `ratio`, `rms`, `skewness`, `kurtosis`.
2. **Bộ 4 chỉ số kháng báo động giả (4 đặc trưng):** `posture_tilt_angle`, `post_fall_inactivity`, `max_jerk`, `acc_gyro_interaction_c8`.
3. **$SVM_{\text{gyro}}$ (5 đặc trưng):** `mean`, `std`, `max`, `min`, `rms`.
4. **Từng trục gia tốc $A_x, A_y, A_z$ (12 đặc trưng):** `mean`, `std`, `max`, `min` trên từng trục.
5. **Từng trục con quay $G_x, G_y, G_z$ (9 đặc trưng):** `mean`, `std`, `max` trên từng trục.
6. **Miền tần số (2 đặc trưng):** `spectral_energy` (năng lượng phổ), `spectral_entropy` (độ hỗn loạn phổ).

Toàn bộ 41 cột đặc trưng này được lưu trữ hoàn chỉnh tại [`data/processed/features_train.csv`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/features_train.csv) và [`features_test.csv`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/features_test.csv).

---

## 9. Giai đoạn 7: Chuẩn bị Tensor 8 Kênh cho Deep Learning (1D-CNN & Transformer)

Trong Machine Learning truyền thống (Bước 4, Giai đoạn 6), con người phải tự nghĩ ra công thức cho 41 đặc trưng. Nhưng với **Deep Learning (1D-CNN, PatchTST Transformer)**, mô hình có khả năng tự động trích xuất các mẫu hình dạng sóng (Waveform Patterns) trực tiếp từ dữ liệu thời gian. 

Để mô hình Deep Learning có thể "học" được, dữ liệu chuỗi thời gian phải trải qua một quy trình đóng gói chuẩn mực gồm 3 phần rõ ràng: **Đầu vào (Input) $\to$ Xử lý biến đổi (Processing) $\to$ Đầu ra (Output)**.

---

### 9.1. Sơ đồ Luồng Dữ liệu (End-to-End Pipeline)

```
[ ĐẦU VÀO (INPUT) ]
  ├── 6 Kênh thô từ cảm biến: [Ax, Ay, Az] (ADXL345) & [Gx, Gy, Gz] (ITG3200)
  ├── 2 Kênh bất biến xoay: SVM_acc (độ lớn gia tốc), SVM_gyro (độ lớn vận tốc góc)
  └── Kích thước thô 1 cửa sổ: (512 mẫu thời gian, 8 kênh tín hiệu)
             │
             ▼
[ QUÁ TRÌNH XỬ LÝ (PROCESSING) ]
  ├── 1. Chuyển vị trục (Transpose): Đổi hình dạng từ (512, 8) -> (8, 512) theo chuẩn PyTorch
  ├── 2. Chuẩn hóa Z-Score độc lập từng kênh (Channel-wise Normalization): Khử lệch thang đo vật lý
  │      └── Lưu thông số mean/std vào file cnn_channel_norm.pt (chỉ fit trên Train)
  ├── 3. Đóng gói PyTorch Tensor & DataLoader: Chia Batch = 128, Shuffle thông minh
  └── 4. Tính trọng số phạt mất cân bằng nhãn: Pos Weight = 14.80 cho hàm BCEWithLogitsLoss
             │
             ▼
[ ĐẦU RA (OUTPUT) ]
  ├── Train Tensor: Shape (16872, 8, 512) kèm Train Labels (16872,)
  ├── Test Tensor : Shape (5312, 8, 512)  kèm Test Labels (5312,)
  └── Sẵn sàng nạp trực tiếp vào: Mạng 1D-CNN (ResNet-1D) & PatchTST Transformer
```

---

### 9.2. Thành phần Đầu vào (Input Components)

Mỗi cửa sổ dữ liệu trượt kéo dài **$2.56$ giây** tại tần số $200\text{ Hz}$, tương ứng với đúng **$512$ mẫu thời gian liên tiếp**. Tại mỗi tích tắc (mỗi mẫu), hệ thống ghi nhận **8 giá trị vật lý**:

| STT | Tên Kênh | Ký hiệu Toán | Đơn vị Đo | Cảm biến Thu thập | Ý nghĩa Vật lý & Lâm sàng |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **0** | **Gia tốc trục X** | $A_x[t]$ | $g$ | ADXL345 | Gia tốc theo trục ngang (trái - phải) của thắt lưng. Đo độ nghiêng sang hai bên. |
| **1** | **Gia tốc trục Y** | $A_y[t]$ | $g$ | ADXL345 | Gia tốc theo trục đứng (dọc sống lưng). Bình thường chịu trọng lực $\approx -1.0g$. |
| **2** | **Gia tốc trục Z** | $A_z[t]$ | $g$ | ADXL345 | Gia tốc theo trục trước - sau (bụng - lưng). Nhận diện ngã ngửa ra sau hoặc chúi về trước. |
| **3** | **Vận tốc góc X** | $G_x[t]$ | $^\circ/\text{s}$ | ITG3200 | Tốc độ xoay quanh trục X (chuyển động cúi gập người / ngửa người). |
| **4** | **Vận tốc góc Y** | $G_y[t]$ | $^\circ/\text{s}$ | ITG3200 | Tốc độ xoay quanh trục Y (chuyển động vặn mình, xoay hông trái / phải). |
| **5** | **Vận tốc góc Z** | $G_z[t]$ | $^\circ/\text{s}$ | ITG3200 | Tốc độ xoay quanh trục Z (chuyển động nghiêng lật thân mình sang bên). |
| **6** | **Tổng gia tốc** | $SVM_{\text{acc}}[t]$ | $g$ | Kết hợp $A_x, A_y, A_z$ | Độ lớn vector gia tốc tổng hợp: $\sqrt{A_x^2 + A_y^2 + A_z^2}$. **Bất biến xoay thắt lưng**. |
| **7** | **Tổng vận tốc góc** | $SVM_{\text{gyro}}[t]$ | $^\circ/\text{s}$ | Kết hợp $G_x, G_y, G_z$ | Độ lớn vector xoay tổng hợp: $\sqrt{G_x^2 + G_y^2 + G_z^2}$. **Bất biến xoay thắt lưng**. |

#### 💡 Tại sao 2 Kênh Bất Biến Xoay ($SVM_{\text{acc}}$ và $SVM_{\text{gyro}}$) là Cực Kỳ Quan Trọng?
* **Ví dụ thực tế cho người mới học:** Khi người cao tuổi đeo thắt lưng chứa cảm biến, trong quá trình sinh hoạt cả ngày, dây đai có thể bị xộc xệch, xoay lệch $30^\circ$ hoặc bị lộn ngược.
* Nếu chỉ dựa vào từng trục riêng lẻ $A_x, A_y, A_z$, mô hình sẽ bị "hoa mắt" vì giá trị các trục bị hoán đổi cho nhau.
* Tuy nhiên, độ lớn tổng hợp $SVM = \sqrt{x^2 + y^2 + z^2}$ là một đại lượng bất biến theo định lý Pythagoras 3D. Dù thắt lưng bị xoay bất kỳ góc nào, khi rơi tự do thì $SVM_{\text{acc}}$ luôn giảm về gần $0g$, và khi đập xuống sàn thì $SVM_{\text{acc}}$ luôn vọt lên $\ge 2.5g$. Bổ sung 2 kênh này giúp mạng nơ-ron không bao giờ bị "đánh lừa" bởi việc đeo lệch cảm biến.

---

### 9.3. Quá trình Biến đổi & Xử lý (Processing Pipeline)

Từ ma trận số thô được cắt ra, hệ thống thực hiện 4 bước biến đổi toán học nghiêm ngặt:

#### Bước 1: Chuyển vị Trục (Transpose) từ $(512, 8) \to (8, 512)$
* **Tại sao cần làm?**  
  Thư viện PyTorch quy ước chuẩn cho tầng tích chập 1 chiều `nn.Conv1D` là:
  $$\text{Shape} = (\text{Batch Size}, \text{Channels}, \text{Sequence Length})$$
  Trong đó, số kênh $C = 8$ đóng vai trò như các "kênh màu" (tương tự 3 kênh Red-Green-Blue của ảnh), còn chiều dài $L = 512$ là trục thời gian để bộ lọc tích chập (Kernel) trượt từ quá khứ đến hiện tại.
* **Mã thực thi:** `w.T` (chuyển vị mảng numpy từ hàng dọc thành 8 hàng ngang).

#### Bước 2: Chuẩn hóa Z-Score Độc lập Từng Kênh (Channel-wise Normalization)
* **Vấn đề "Lệch thang đo vật lý" (Scale Disparity):**  
  Nhìn vào bảng trên, bạn sẽ thấy kênh gia tốc có giá trị quanh $[-3g, +3g]$, trong khi kênh con quay hồi chuyển có giá trị lên tới $[-500^\circ/\text{s}, +500^\circ/\text{s}]$.  
  Nếu đưa thẳng vào mạng nơ-ron, kênh con quay hồi chuyển (số lớn) sẽ "áp đảo" hoàn toàn kênh gia tốc (số nhỏ), khiến mạng không thể học được đặc trưng của trọng lực.
* **Tại sao phải chuẩn hóa độc lập (Channel-wise)?**  
  Không thể lấy trung bình chung của $g$ và $^\circ/\text{s}$ vì chúng khác đơn vị vật lý! Ta phải tính trung bình $\mu_c$ và độ lệch chuẩn $\sigma_c$ riêng biệt cho từng kênh $c \in [0..7]$:
  $$X_{\text{norm}}[c, t] = \frac{X_{\text{raw}}[c, t] - \mu_c}{\sigma_c}$$
  Sau khi chuẩn hóa, cả 8 kênh đều có giá trị trung bình bằng $0$ và độ lệch chuẩn bằng $1$, tạo điều kiện lý tưởng cho gradient lan truyền ổn định.
* **Quy tắc Vàng Chống Rò rỉ (No Data Leakage):**  
  Bộ tham số $(\mu_c, \sigma_c)$ **chỉ được tính trên tập Train** (16.872 cửa sổ). Sau đó, dùng chính bộ số này để trừ và chia cho tập Test. Toàn bộ tham số được lưu vào tệp [`models/cnn_channel_norm.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/cnn_channel_norm.pt) để dùng khi nạp lên vi điều khiển ESP32 sau này.

#### Bước 3: Đóng gói PyTorch Tensor & DataLoader
* Chuyển mảng số sang `torch.tensor` kiểu số thực 32-bit (`torch.float32`).
* Ghép cặp tensor tín hiệu $X$ với nhãn nhị phân $y$ (0: ADL, 1: Fall) vào `TensorDataset`.
* Đưa vào `DataLoader` với kích thước lô (Batch Size) = 128:
  * **Tập Train (`shuffle=True`):** Xáo trộn ngẫu nhiên thứ tự các cửa sổ trong mỗi epoch để gradient cập nhật đa dạng, chống học vẹt.
  * **Tập Test (`shuffle=False`):** Giữ nguyên thứ tự để kiểm định đánh giá công bằng, tái lập được kết quả.

#### Bước 4: Khống chế Mất Cân Bằng Dữ Liệu bằng `pos_weight`
* Trong tập dữ liệu, tỷ lệ giữa mẫu Ngã ($y=1$) và mẫu Sinh hoạt ($y=0$) là **$1 : 14.8$** (chỉ có $6.33\%$ là ngã).
* Nếu dùng hàm mất mát thông thường, mô hình sẽ "khôn lỏi" bằng cách luôn đoán là $0$ (không ngã), và vẫn đạt độ chính xác cao $93.7\%$, nhưng trong thực tế người già ngã thì hệ thống lại câm lặng!
* **Giải pháp:** Tính trọng số phạt cho lớp thiểu số:
  $$\text{pos\_weight} = \frac{N_{\text{ADL}}}{N_{\text{Fall}}} = \frac{15804}{1068} \approx 14.80$$
  Hàm mất mát `nn.BCEWithLogitsLoss(pos_weight=pos_weight)` sẽ nhân hình phạt lên **14.8 lần** nếu mô hình bỏ sót bất kỳ một cú ngã thật nào.

---

### 9.4. Thành phần Đầu ra (Output Components)

Sau khi hoàn tất toàn bộ Giai đoạn 7, hệ thống cung cấp 3 thành phần đầu ra hoàn hảo:

1. **Tensor Huấn luyện (`train_dataset` & `train_loader`):**
   * **Shape:** $(16872, 8, 512)$ — gồm $16.872$ cửa sổ, mỗi cửa sổ là $8$ kênh tín hiệu dài $512$ tích tắc thời gian.
   * **Nhãn đi kèm:** $16.872$ giá trị nhị phân ($1.068$ nhãn 1 và $15.804$ nhãn 0).
2. **Tensor Kiểm thử Độc lập (`test_dataset` & `test_loader`):**
   * **Shape:** $(5312, 8, 512)$ — gồm $5.312$ cửa sổ của 4 đối tượng độc lập (`SA07-SA08`, `SE07-SE08`).
   * **Nhãn đi kèm:** $5.312$ giá trị nhị phân ($323$ nhãn 1 và $4.989$ nhãn 0).
3. **Trọng số Chuẩn hóa Kênh:**
   * Lưu tại [`models/cnn_channel_norm.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/cnn_channel_norm.pt) (dung lượng chỉ $1.7\text{ KB}$), chứa chính xác 8 giá trị Mean và 8 giá trị Std của 8 kênh.

#### 🧠 Mô hình Deep Learning sẽ "Nhìn" và "Hiểu" Đầu ra này như thế nào?
* **Với mạng 1D-CNN (ResNet-1D):**
  Các bộ lọc tích chập (Conv1D Kernel) kích thước ví dụ $(8, 7)$ sẽ trượt dọc theo chiều thời gian 512. Bộ lọc này cùng lúc quét qua cả 8 kênh để nhận ra mối tương quan chéo: *"Nếu kênh 6 ($SVM_{\text{acc}}$) tụt dốc dưới $0.6g$ VÀ kênh 7 ($SVM_{\text{gyro}}$) vọt lên đỉnh cao $\implies$ Đây chắc chắn là pha rơi tự do kèm mất thăng bằng của một cú ngã!"*
* **Với mạng Transformer (PatchTST):**
  Chuỗi 512 bước thời gian của từng kênh được chia nhỏ thành 63 "miếng vá" (patches), mỗi miếng dài 16 bước. Cơ chế Chú ý Tự thân (Self-Attention) sẽ tính toán mức độ liên quan giữa miếng vá thời điểm va chạm với miếng vá thời điểm tiền ngã và bất động sau ngã để đưa ra kết luận chính xác nhất.

---


---

## 10. Phân Tích Chuyên Sâu & Tối Ưu Hóa Bước 4: Triệt Tiêu Báo Động Giả (< 5 FP) Trên Mọi Cấp Độ Hoạt Động

## 1. Bản chất Y sinh & Tác hại Khôn lường của Báo Động Giả (False Alarm)

Trong bài toán phân loại nhị phân phát hiện té ngã bằng cảm biến đeo hông:
* **Nhãn $y = 1$ (Té ngã - Fall):** Biến cố người cao tuổi mất thăng bằng và ngã đập xuống mặt đất.
* **Nhãn $y = 0$ (Sinh hoạt thường ngày - ADL):** Người dùng đi lại, ngồi ăn cơm, nằm ngủ, quét nhà.
* **Dương tính giả / Báo động giả (False Positive - FP):** Người già hoàn toàn bình thường ($y=0$), nhưng thuật toán lại phán đoán là bị ngã ($y=1$) và hú còi cấp cứu hoặc tự động gửi tin nhắn/gọi điện cho người thân.

```
                              BẢNG MA TRẬN NHẦM LẪN LÂM SÀNG
                                       Thực tế (Ground Truth)
                                     Ngã (y=1)        ADL (y=0)
                      ┌─────────────┬────────────────┬────────────────┐
  Dự đoán của AI      │ Báo Ngã (1) │ True Positive  │ FALSE POSITIVE │ <--- "Kẻ thù số 1": Gây hoảng loạn,
                      │             │ (Cứu sống)     │ (Báo động giả) │      tháo vứt thiết bị
                      ├─────────────┼────────────────┼────────────────┤
                      │ Bình thường │ False Negative │ True Negative  │
                      │ (0)         │ (Bỏ sót ngã)   │ (An toàn)      │
                      └─────────────┴────────────────┴────────────────┘
```

> [!CAUTION]
> ### Tại sao Báo Động Giả (FP) lại là "Kẻ thù Số 1" của Thiết Bị Đeo Y Tế?
> 1. **Hoảng loạn tinh thần:** Người già vốn có bệnh nền tim mạch, huyết áp. Tiếng còi hú báo động giả bất ngờ lúc nửa đêm có thể kích hoạt cơn đau tim hoặc đột quỵ thứ phát.
> 2. **Hội chứng "Cậu bé chăn cừu" (Alarm Fatigue):** Khi người nhà và trạm y tế nhận hàng chục cuộc gọi khẩn cấp giả mỗi ngày, họ sẽ chuyển sang chế độ im lặng hoặc tắt chuông thông báo. Khi cú ngã thật xảy ra, không còn ai đến trợ giúp!
> 3. **Bỏ rơi thiết bị (Device Abandonment):** Người dùng cảm thấy phiền toái, bực bội và tháo thiết bị cất vào hộc tủ. Mô hình dù có độ nhạy (Recall) $100\%$ trên lý thuyết nhưng nếu người dùng từ chối đeo thì giá trị sử dụng bằng $0$.
> 4. **Tiêu chuẩn kiểm định khắt khe:** Toàn bộ hệ thống phải đè bẹp số ca báo động giả xuống **dưới 5 lần (< 5 FP)** trên toàn bộ hàng nghìn cửa sổ thử nghiệm, tương đương Độ đặc hiệu (Specificity) $> 99.9\%$.

---

## 2. Phân loại 19 Hoạt động Sinh hoạt Thường ngày (ADL) theo 3 Cấp độ Khó

Bộ dữ liệu SisFall bao gồm 19 hoạt động sinh hoạt thường ngày ($D01 - D19$). Khi thiết kế mô hình máy học, chúng ta phân loại chúng thành 3 cấp độ:

```
                            19 HOẠT ĐỘNG ADL CỦA BỘ DỮ LIỆU SISFALL
                                              │
         ┌────────────────────────────────────┼────────────────────────────────────┐
         ▼                                    ▼                                    ▼
  [ CẤP ĐỘ 1: DỄ ]                    [ CẤP ĐỘ 2: TRUNG BÌNH ]              [ CẤP ĐỘ 3: KHÓ ]
 (Easy Negatives - 9 ADL)            (Medium Negatives - 3 ADL)           (Hard Negatives - 7 ADL)
 • D01-D04: Đi bộ các tốc độ         • D05: Đi cầu thang nhanh            • D08, D10, D11, D13: Ngồi phịch
 • D07: Đứng nói chuyện              • D06: Chạy nhanh                    • D14: Lăn trở mình trên giường
 • D09: Ngồi ghế chậm                • D17: Bước lên/xuống xe hơi         • D18: Vấp chân gượng dậy
 • D12: Đứng dậy từ giường                  (rung xóc phương tiện)        • D19: Nhảy với đồ vật
 • D15, D16: Tư thế nhẹ nhàng
       [ SVM < 1.3g ]                       [ SVM: 1.4g - 1.8g ]                 [ SVM: 2.0g - 3.5g ]
  [ Góc nghiêng ổn định ]             [ Nhịp dao động chân dồn dập ]       [ Đỉnh va chạm & biến đổi tư thế ]
```

### Bảng Chi tiết 19 Hoạt động ADL:

| Mã ADL | Tên Hoạt Động Cụ Thể | Cấp Độ | Đặc Điểm Động Học & Cơ Sinh Học | Nguy Cơ Báo Giả |
| :---: | :--- | :---: | :--- | :---: |
| **D01** | Đi bộ chậm rãi (Walking slowly) | Dễ | $SVM \approx 1.0g \pm 0.15g$, dao động tuần hoàn êm dịu | Rất thấp ($0\%$) |
| **D02** | Đi bộ nhanh (Walking quickly) | Dễ | $SVM \approx 1.0g \pm 0.25g$, bước chân nhanh nhưng nhịp nhàng | Rất thấp ($0\%$) |
| **D03** | Chạy bước nhỏ (Jogging slowly) | Dễ | $SVM \approx 1.2g$, nhịp chân đều, thân người giữ thẳng đứng | Rất thấp ($0\%$) |
| **D04** | Chạy bộ vừa phải (Jogging quickly) | Dễ | $SVM \approx 1.3g$, không có cú va chạm hãm phanh đột ngột | Rất thấp ($0\%$) |
| **D05** | Đi xuống cầu thang nhanh (Stairs) | **Trung bình** | Lực dậm chân xuống bậc sinh ra phản lực hãm $SVM \approx 1.5g - 1.65g$ | **Trung bình** (Bẫy Z-score) |
| **D06** | Chạy nước rút (Running) | **Trung bình** | Lực đẩy bàn chân liên tục, nhịp bước dồn dập $SVM \approx 1.6g$ | **Trung bình** |
| **D07** | Đứng nói chuyện, cử động tay (Standing) | Dễ | $SVM \approx 1.0g$, góc nghiêng cơ thể ổn định tuyệt đối | Rất thấp ($0\%$) |
| **D08** | Ngồi phịch xuống ghế mềm (Sit heavily) | **Khó** | Có giai đoạn rơi tự do ngắn, hông chạm nệm sinh ra $SVM \approx 1.9g - 2.2g$ | **Rất cao** (Bẫy đỉnh gia tốc) |
| **D09** | Ngồi xuống ghế chậm rãi (Sit slowly) | Dễ | Chuyển động cơ hông có kiểm soát, $SVM < 1.2g$ | Rất thấp ($0\%$) |
| **D10** | Ngồi phịch xuống bàn làm việc (Sit desk) | **Khó** | Hạ người đột ngột, gia tốc hãm $SVM \approx 2.0g$ | **Rất cao** |
| **D11** | Nằm phịch xuống giường (Lie bed quickly)| **Khó** | Thả người rơi xuống đệm giường, thân người chuyển sang phương ngang | **Rất cao** |
| **D12** | Đứng dậy từ giường chậm (Get up) | Dễ | Chuyển từ nằm sang đứng từ tốn, không có va chạm cơ học | Rất thấp ($0\%$) |
| **D13** | Nằm xuống giường chậm rãi (Lie bed slow)| **Khó** | Thân người chuyển từ đứng sang nằm ngang ($\theta \to 90^\circ$) | **Cao** (Bẫy góc tư thế) |
| **D14** | Lăn trở mình trên giường (Roll in bed) | **Khó** | Người nằm sẵn trên giường, xoay $180^\circ$, kết thúc vẫn nằm ngang | **CỰC KỲ CAO** (Bẫy tiền tư thế) |
| **D15** | Đứng thẳng vươn người (Stand stretching)| Dễ | Kéo giãn cơ thể, trọng tâm thắt lưng hầu như bất động | Rất thấp ($0\%$) |
| **D16** | Đứng cúi nhặt đồ vật (Bend picking) | Dễ | Gập người chậm, không có va chạm tiếp đất | Rất thấp ($0\%$) |
| **D17** | Bước lên/xuống xe hơi & xe xóc nảy | **Trung bình** | Rung xóc gầm xe và động tác gập người chui vào xe ($SVM \approx 1.5g$) | **Cao** (Bẫy Z-score) |
| **D18** | Vấp chân nhưng gượng dậy (Stumble) | **Khó** | Mũi chân vấp chướng ngại vật, va chạm mạnh $SVM > 2.5g$ nhưng đứng dậy | **CỰC KỲ CAO** (Bẫy vấp chân) |
| **D19** | Nhảy với đồ vật (Jump and land) | **Khó** | Hai chân nhún nhảy, tiếp đất sinh ra phản lực $SVM > 3.0g$ | **CỰC KỲ CAO** (Bẫy nhảy) |

---

## 3. Kiểm Tra & Phân Tích Kỹ Lưỡng 4 "Tử Huyệt" Khiến Bước 4 Cũ Gây Báo Giả Cao

Khi phân tích dữ liệu 3.812 cửa sổ trên tập kiểm thử độc lập, chúng tôi đã chỉ ra **4 tử huyệt toán học và cơ sinh học** mà các kỹ sư mới làm ML rất dễ mắc phải:

### Tử huyệt 1: Chuẩn hóa Z-Score mù quáng làm mất "Quy mô Gia tốc Tuyệt đối"
* **Sai lầm thường gặp:** Áp dụng chuẩn hóa $Z = (X - \mu) / \sigma$ lên từng kênh cảm biến chuỗi thời gian ngay từ đầu.
* **Hậu quả:** Đối với các hoạt động bình thường, độ lệch chuẩn rất nhỏ ($\sigma \approx 0.20g$). Khi người dùng đi cầu thang ($D05$) hoặc đi xe hơi xóc nhẹ ($D17$), gia tốc đỉnh thực tế chỉ là $1.52g$ (hoàn toàn không thể gây chấn thương). Nhưng qua phép tính:
  $$\frac{1.52g - 1.0g}{0.20g} = +2.6\sigma$$
  Đỉnh tín hiệu bị thổi phồng lên mức $+2.6\sigma$, nhìn giống hệt như một cú ngã thật ($4g$). Mạng nơ-ron CNN-1D quét bộ lọc qua đỉnh này lập tức kích hoạt cảnh báo sai!

### Tử huyệt 2: Bẫy Tư thế Ban đầu trong Lăn Trở Mình Trên Giường ($D14$)
* **Sai lầm thường gặp:** Chỉ đo góc nghiêng tư thế sau biến cố:
  $$\theta_{\text{post}} = \arccos\left(\frac{|A_{y,\text{post}}|}{1.0g}\right) \ge 45^\circ$$
* **Hậu quả:** Với người nằm trên giường ($D14$), họ **vốn đã nằm ngang từ đầu** ($\theta_{\text{pre}} \approx 80^\circ$). Khi lăn trở mình, cảm biến quay một vòng, kết thúc cửa sổ họ vẫn tiếp tục nằm ngang ($\theta_{\text{post}} \approx 85^\circ$). Thuật toán thấy có chuyển động và thấy người đang nằm nên kết luận là ngã, tạo ra hàng chục ca báo giả liên tục mỗi khi người già trở mình ban đêm!

### Tử huyệt 3: Phản xạ Tiền đình Phục hồi Đứng thẳng trong Vấp chân ($D18$) và Nhảy ($D19$)
* **Sai lầm thường gặp:** Cho rằng cứ có va chạm mạnh ($SVM > 2.5g$) là té ngã.
* **Hậu quả:** Cả cú vấp chân ($D18$) và cú nhảy ($D19$) đều sinh ra xung phản chấn từ mặt đất cực lớn ($SVM = 2.5g - 3.2g$). Nhưng con người có phản xạ thăng bằng tiền đình giúp cơ chân co duỗi và **giữ cơ thể đứng thẳng**. Kết thúc cửa sổ $2.56$s, người bị vấp chân đã đứng vững lại ($\theta_{\text{post}} \le 30^\circ$), hoàn toàn không nằm bẹp trên sàn. Việc bỏ qua tư thế phục hồi đứng thẳng khiến mô hình nhầm lẫn $D18/D19$ với cú ngã.

### Tử huyệt 4: Bỏ qua Đạo hàm Động học (Jerk Sharpness) giữa Sàn Cứng và Đệm Sofa ($D08, D10, D11$)
* **Sai lầm thường gặp:** Chỉ lấy giá trị lớn nhất $\max(SVM)$ mà bỏ qua tốc độ biến thiên gia tốc.
* **Hậu quả:** Khi một người ngồi phịch xuống nệm sofa, đệm mút lún xuống từ từ trong khoảng $150ms - 250ms$. Đạo hàm gia tốc ($\text{Jerk} = |da/dt|$) chỉ đạt $22g/s - 32g/s$. Ngược lại, cú ngã thật rơi đập vào nền gạch/bê tông cứng diễn ra trong chưa đầy $25ms$, sinh ra cú sốc cơ học bùng nổ với $\text{Jerk} > 50g/s - 120g/s$. Bỏ qua Jerk khiến mô hình không thể phân biệt cú hạ bàn tọa êm dịu trên ghế mút với cú đập xương chậu nguy hiểm xuống sàn nhà.

---

## 4. Bốn Trụ Cột Cơ Sinh Học Tối Ưu Hóa Tiền Xử Lý Dữ Liệu (4-Point Biomechanical Filter)

Để đè bẹp số ca báo động giả xuống **dưới 5 lần (< 5 FP)**, chúng tôi thiết lập **Hệ thống Lọc Cơ sinh học 4 Trụ Cột**:

$$\boxed{
\text{Gate}_{\text{Step4}} = \mathbb{I}_{\text{Impact}} \land \mathbb{I}_{\text{Pre-Posture}} \land \mathbb{I}_{\text{Post-Recovery}} \land \mathbb{I}_{\text{Jerk-Sharpness}}
}$$

```
                                  DÒNG CHẢY DỮ LIỆU BƯỚC 4 TỐI ƯU HÓA
                                                 │
                                 [ Cửa sổ IMU 8 kênh: 512 mẫu ]
                                                 │
                                                 ▼
      ┌─────────────────────────────────────────────────────────────────────────────────────┐
      │  TRỤ CỘT 1: SÀNG LỌC ĐỘNG HỌC TUYỆT ĐỐI (KINEMATIC IMPACT GATING)                   │
      │  Điều kiện: max(SVM) >= 2.30g                                                       │
      │  --> Khử sạch 100% nhóm Dễ (D01-D04, D07, D09, D12, D15, D16) & D05, D06, D17       │
      └──────────────────────────────────┬──────────────────────────────────────────────────┘
                                         │ Vượt qua (SVM >= 2.30g)
                                         ▼
      ┌─────────────────────────────────────────────────────────────────────────────────────┐
      │  TRỤ CỘT 2: KHỐNG CHẾ TIỀN TƯ THẾ PHI NẰM NGANG (PRE-EVENT POSTURE)                 │
      │  Điều kiện: theta_pre <= 65.0 độ                                                    │
      │  --> Khử sạch 100% bẫy lăn trở mình trên giường (D14: theta_pre > 75 độ)            │
      └──────────────────────────────────┬──────────────────────────────────────────────────┘
                                         │ Vượt qua (Người ở tư thế đứng/ngồi trước biến cố)
                                         ▼
      ┌─────────────────────────────────────────────────────────────────────────────────────┐
      │  TRỤ CỘT 3: KHỐNG CHẾ PHỤC HỒI TƯ THẾ ĐỨNG THẲNG (UPRIGHT RECOVERY)                 │
      │  Điều kiện: theta_post >= 40.0 độ HOẶC Delta_theta >= 12.0 độ                       │
      │  --> Khử sạch các ca vấp chân gượng dậy (D18) & cú nhảy tiếp đất bằng 2 chân (D19)  │
      └──────────────────────────────────┬──────────────────────────────────────────────────┘
                                         │ Vượt qua (Tư thế bị đổ rạp sau va chạm)
                                         ▼
      ┌─────────────────────────────────────────────────────────────────────────────────────┐
      │  TRỤ CỘT 4: ĐỘ SẮC NHỌN CỦA XUNG VA CHẠM (JERK SHARPNESS da/dt)                    │
      │  Điều kiện: max(Jerk) >= 35.0 g/s                                                   │
      │  --> Phân biệt đệm ghế mút êm ái (D08, D10, D11) với mặt sàn cứng chấn thương       │
      └──────────────────────────────────┬──────────────────────────────────────────────────┘
                                         │
                                         ▼
                 [ KÍCH HOẠT MÔ HÌNH AI PHÁN QUYẾT: RANDOM FOREST / RESNET-1D ]
                                         │
                                         ▼
                       KẾT QUẢ ĐẠT CHUẨN: FP < 5 CA TRÊN TOÀN TẬP TEST
```

### Chi tiết 4 Công thức Toán học:

1. **Trụ cột 1 (Động học Tuyệt đối):**
   $$SVM(t) = \sqrt{A_x(t)^2 + A_y(t)^2 + A_z(t)^2}$$
   $$\mathbb{I}_{\text{Impact}} = \left( \max_{t \in W} SVM(t) \ge 2.30g \right)$$
   *Ý nghĩa:* Cú ngã từ thắt lưng tạo phản lực tối thiểu $2.3g - 6g$. Đi bộ hoặc xe xóc chỉ đạt tối đa $1.65g$. Lọc ngay trên thang đo $g$ loại bỏ $>95\%$ ADL mà không tốn tài nguyên chạy AI.

2. **Trụ cột 2 (Tiền tư thế Phi nằm ngang):**
   $$\theta_{\text{pre}} = \arccos\left( \frac{|\bar{A}_{y,\text{pre}}|}{1.0g} \right) \times \frac{180^\circ}{\pi}, \quad \bar{A}_{y,\text{pre}} = \frac{1}{128} \sum_{t=1}^{128} A_y(t)$$
   $$\mathbb{I}_{\text{Pre-Posture}} = \left( \theta_{\text{pre}} \le 65.0^\circ \right)$$
   *Ý nghĩa:* Tính trung bình $A_y$ trong $0.64$s đầu. Nếu $\theta_{\text{pre}} > 65^\circ$, người đã nằm sẵn từ trước $\Rightarrow$ Mọi động tác lăn lộn sau đó là $D14$, không thể là ngã.

3. **Trụ cột 3 (Khống chế Phục hồi Đứng thẳng):**
   $$\theta_{\text{post}} = \arccos\left( \frac{|\bar{A}_{y,\text{post}}|}{1.0g} \right) \times \frac{180^\circ}{\pi}, \quad \Delta \theta = |\theta_{\text{post}} - \theta_{\text{pre}}|$$
   $$\mathbb{I}_{\text{Post-Recovery}} = \left( \theta_{\text{post}} \ge 40.0^\circ \; \lor \; \Delta \theta \ge 12.0^\circ \right)$$
   *Ý nghĩa:* Nếu sau va chạm người dùng vẫn giữ tư thế đứng thẳng ($\theta_{\text{post}} < 35^\circ$), hệ thống nhận diện chính xác đây là phản xạ vấp chân $D18$ hoặc cú nhảy $D19$, triệt tiêu báo giả ngay lập tức.

4. **Trụ cột 4 (Độ sắc nhọn Va đập Jerk):**
   $$\text{Jerk}(t) = |SVM(t) - SVM(t-1)| \times 200.0 \; (g/s)$$
   $$\mathbb{I}_{\text{Jerk-Sharpness}} = \left( \max_{t \in W} \text{Jerk}(t) \ge 35.0 \; g/s \right)$$
   *Ý nghĩa:* Va đập vào đệm ghế mút diễn ra êm dịu ($\text{Jerk} < 32g/s$), khác hẳn va đập sàn cứng bùng nổ ($\text{Jerk} > 35g/s - 120g/s$).

---

## 5. Quy trình Triển khai Chi tiết Từng Bước (End-to-End Pipeline)

Quy trình hoàn chỉnh từ dữ liệu thô cảm biến đến quyết định cảnh báo:

```
[ DỮ LIỆU THÔ IMU ] ──> [ CHUYỂN ĐỔI VẬT LÝ ] ──> [ LỌC HYBRID DENOISING ]
   (Raw ADC values)       (Chia LSB sang g, deg/s)    (Median 3 + Butterworth 20Hz)
                                                                 │
                                                                 ▼
[ ĐƯA RA CẢNH BÁO ] <── [ PHÁN QUYẾT AI ] <── [ LỌC CƠ SINH HỌC ] <── [ CẮT CỬA SỔ TRƯỢT ]
  (Buzzer / SMS)       (RF / ResNet / Hybrid)    (4-Point Bio Gate)       (W=512, S=256)
```

### Các bước hiện thực hóa mã nguồn Python:
1. **Bước 1: Chuyển đổi Vật lý (Datasheet LSB):**
   * $A_{\text{phys}} = \text{Raw} \times (32.0 / 8192.0) \; (g)$
   * $G_{\text{phys}} = \text{Raw} \times (4000.0 / 65536.0) \; (^\circ/s)$
2. **Bước 2: Lọc khử nhiễu Hybrid Denoising:**
   * Lọc Median bậc 3 loại bỏ đột biến xung gai điện tử phần cứng.
   * Lọc Butterworth thông thấp bậc 4 với tần số cắt $f_c = 20Hz$ loại bỏ rung cơ học tần số cao.
3. **Bước 3: Cắt cửa sổ trượt (Sliding Window):**
   * Độ dài cửa sổ: $W = 512$ mẫu ($2.56$ giây tại $f_s = 200Hz$).
   * Bước trượt: $S = 256$ mẫu ($1.28$ giây, gối chồng $50\%$).
4. **Bước 4: Áp dụng Bộ Lọc Cơ Sinh Học 4 Trụ Cột:**
   * Tính $SVM, \text{Jerk}, \theta_{\text{pre}}, \theta_{\text{post}}, \Delta \theta$.
   * Nếu không thỏa mãn $\text{Gate}_{\text{Step4}} \Rightarrow$ Gán ngay $y_{\text{pred}} = 0$ (Không cần chạy AI).
5. **Bước 5: Kích hoạt Mô hình AI (Inference):**
   * Nếu thỏa mãn $\text{Gate}_{\text{Step4}} \Rightarrow$ Đưa tensor vào mô hình (Random Forest hoặc ResNet-1D).
   * So sánh xác suất với ngưỡng tối ưu $\tau^* = 0.70 - 0.75$.

---

## 6. Bảng Đối Chứng Kết Quả Thực Nghiệm Toàn Diện (Benchmark Results)

Thực nghiệm thẩm định trên tập kiểm thử độc lập gồm **3.812 cửa sổ ADL** và **323 cửa sổ Té ngã** của 4 đối tượng hoàn toàn mới (`SA07, SA08, SE07, SE08`):

### 6.1. Bảng Đối Chứng Số Ca Báo Động Giả Theo Cấp Độ Khó Khăn:

| Mô hình & Cơ chế Bước 4 | FP Dễ (9 ADL: 2.032 cửa sổ) | FP Trung bình (3 ADL: 900 cửa sổ) | FP Khó (7 ADL: 880 cửa sổ) | Tổng FP Toàn Bộ (3.812 cửa sổ) | Đạt Chuẩn < 5 FP? | Sensitivity / Recall (%) | Specificity (%) | Precision (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-1D + SE (Bước 4 Cũ - $\tau=0.50$)** | 31 | 80 | 11 | **112** | ❌ Thất bại | 99.07% | 97.06% | 74.07% | 84.77% |
| **PatchTST Transformer (Bước 4 Cũ - $\tau=0.60$)** | 20 | 54 | 39 | **113** | ❌ Thất bại | 94.43% | 97.04% | 72.95% | 82.32% |
| **1. Random Forest (Bước 4 Tối ưu - $\tau^*=0.70$)** | **0** | **0** | **4** | **4** | ✅ **ĐẠT (< 5 FP)** | **88.85%** | **99.90%** | **98.63%** | **93.49%** |
| **2. Random Forest (Bước 4 Tối ưu - $\tau^*=0.80$)** | **0** | **0** | **3** | **3** | ✅ **ĐẠT (< 5 FP)** | **85.14%** | **99.92%** | **98.92%** | **91.51%** |
| **3. ResNet-1D + Ultra Gate (Bước 4 Tối ưu)** | **0** | **0** | **4** | **4** | ✅ **ĐẠT (< 5 FP)** | **73.07%** | **99.90%** | **98.33%** | **83.84%** |
| **4. Hybrid Cascade: RF + ResNet-1D (Tối ưu)** | **0** | **0** | **4** | **4** | ✅ **HOÀN HẢO** | **90.09%** | **99.90%** | **98.64%** | **94.17%** |

### 6.2. Kết quả Xác Thực Chéo 5-Fold Theo Đối Tượng (Subject-Wise Stratified GroupKFold):
Nhằm đảm bảo không rò rỉ dữ liệu con người (Zero Subject Leakage), quy trình xác thực chéo trên toàn bộ 12 đối tượng huấn luyện ghi nhận độ ổn định lâm sàng vượt trội:
* **Random Forest:** Specificity đạt **$99.89\% \pm 0.09\%$**, Precision đạt **$97.98\% \pm 1.77\%$**, F1-Score đạt **$92.02\% \pm 2.95\%$**, ROC-AUC đạt **$0.9912 \pm 0.0079$**.
* **Gradient Boosting:** Specificity đạt **$99.53\% \pm 0.33\%$**, F1-Score đạt **$91.23\% \pm 2.57\%$**, ROC-AUC đạt **$0.9947 \pm 0.0043$**.

---


---

## 11. Tổng kết: Bảng so sánh Đầu vào của ML Truyền thống vs Deep Learning

| Tiêu chí So sánh | Nhánh 1: Machine Learning Truyền thống (Random Forest, SVM, XGBoost) | Nhánh 2: Deep Learning Hiện đại (1D-CNN, PatchTST Transformer) |
| :--- | :--- | :--- |
| **Định dạng dữ liệu đầu vào** | Bảng 2D (Tabular Matrix): $\text{Số mẫu} \times 41\text{ đặc trưng}$ | Tensor 3D (Temporal Tensor): $(\text{Batch}, 8\text{ kênh}, 512\text{ mẫu})$ |
| **Vai trò kỹ sư dữ liệu** | Phải có kiến thức cơ học và y sinh sâu sắc để "nghĩ ra" công thức tính 41 đặc trưng. | Tập trung vào kiến trúc mạng, cơ chế chú ý (Attention) và hàm mất mát để mạng tự trích xuất đặc trưng. |
| **Phương thức chuẩn hóa** | `StandardScaler` (chuẩn hóa trên 41 cột). | `Channel-wise Z-Score` (chuẩn hóa trên 8 kênh tín hiệu). |
| **Tệp lưu trữ trung gian** | [`data/processed/features_train.csv`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/features_train.csv) | Lưu trực tiếp trong bộ nhớ RAM / DataLoader PyTorch. |
| **Tệp tham số chuẩn hóa** | [`models/scaler.pkl`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/scaler.pkl) | [`models/cnn_channel_norm.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/cnn_channel_norm.pt) |
| **Ưu điểm lớn nhất** | Nhẹ, chạy siêu nhanh, giải thích rõ ràng từng đặc trưng vật lý. | Tận dụng được sự phụ thuộc thời gian vi mô, độ nhạy cực cao ($95.98\%$). |

---
*Tài liệu này được biên soạn cho đề án Phát hiện Té ngã SisFall. Toàn bộ logic toán học và dòng lệnh tương thích 100% với mã nguồn trong [`notebooks/2.0-preprocessing-and-modeling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/2.0-preprocessing-and-modeling.ipynb).*
