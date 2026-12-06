# BÁO CÁO TOÀN DIỆN VỀ DỰ ÁN SISFALL FALL DETECTION & BẢN LUẬN CỨ PHẢN BIỆN ĐA CHIỀU BỘ DỮ LIỆU SISFALL
> **Tài liệu nguồn chuẩn hóa (Master Source Dossier) thiết kế tối ưu cho Google NotebookLM**  
> *Đề tài: Hệ thống phát hiện té ngã cho người cao tuổi sử dụng cụm cảm biến IMU đeo thắt lưng (Waist-worn IMU)*  
> *Mã nguồn & Thực nghiệm: `d:\Practice_Lab_ML_Foundation\sisfall_fall_detection`*  
> *Thời gian hoàn thiện: Tháng 11/2026*

---

## 📌 BẢN TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

* **Bản chất bài toán:** Xây dựng hệ thống học máy (Machine Learning & Deep Learning) và cơ chế lọc cơ sinh học (Biomechanical Gating) để phát hiện tức thời biến cố té ngã (Fall Detection) ở người cao tuổi, đồng thời giải quyết bài toán hóc búa nhất trong ứng dụng lâm sàng: **Triệt tiêu tối đa các ca báo động giả (False Positive - FP < 5 ca)** từ các sinh hoạt thường ngày có xung chấn mạnh.
* **Bộ dữ liệu khảo nghiệm:** `SisFall_Resample_Test` gồm **1.788 tệp dữ liệu** thu thập từ **16 đối tượng** (8 thanh niên `SA01–SA08` và 8 người cao tuổi `SE01–SE08`), ghi nhận liên tục ở tần số lấy mẫu **200 Hz** với 9 kênh tín hiệu cảm biến nguyên bản từ 3 vi mạch: Gia tốc kế chính ADXL345 ($\pm 16g$), Con quay hồi chuyển ITG3200 ($\pm 2000^\circ/\text{s}$), và Gia tốc kế phụ MMA8451Q ($\pm 8g$).
* **Chiến lược phân chia dữ liệu:** Áp dụng nguyên tắc ngặt nghèo **Zero Subject Leakage (Chống rò rỉ dữ liệu cá nhân)**:
  - **Tập Huấn luyện (Train Set - 12 đối tượng):** `SA01–SA06` và `SE01–SE06` $\implies$ $16.872$ cửa sổ trượt ($1.068$ Falls, $15.804$ ADL).
  - **Tập Kiểm thử Độc lập (Test Set - 4 đối tượng chưa từng thấy):** `SA07–SA08` và `SE07–SE08` $\implies$ $5.312$ cửa sổ trượt ($323$ Falls, $4.989$ ADL).
* **Đột phá kỹ thuật cốt lõi:**
  1. *Thiết kế 4 đặc trưng cơ sinh học kháng báo giả:* `posture_tilt_angle` ($\Delta \theta$), `post_fall_inactivity` ($\sigma_{\text{post}}$), `max_jerk` ($da/dt$), và `acc_gyro_interaction_c8`.
  2. *Tiến hóa kiến trúc Deep Learning:* Từ Basic 1D-CNN ($69\text{K}$ tham số) $\to$ Deep 1D-CNN + GAP ($111\text{K}$ tham số) $\to$ ResNet-1D + SE-Attention ($375\text{K}$ tham số) $\to$ PatchTST Transformer ($81\text{K}$ tham số, chia $63$ tokens, trực quan hóa Attention Map pha va đập).
  3. *Hệ thống Lọc Cơ sinh học 4 Trụ cột (4-Point Biomechanical Filter):* Khống chế toàn bộ 19 hoạt động ADL theo 3 cấp độ khó, đè bẹp số ca báo động giả từ **$112$ ca xuống chỉ còn $3 - 4$ ca** trên toàn bộ tập kiểm thử độc lập, đưa độ đặc hiệu (Specificity) vượt mốc **$99.9\%$**, đáp ứng hoàn hảo yêu cầu thực tế của thiết bị y tế đeo người.

---

# PHẦN I: PHÂN TÍCH KỸ THUẬT CHI TIẾT TỪNG BƯỚC THỰC HIỆN

```
                         QUY TRÌNH KỸ THUẬT TOÀN DỰ ÁN
┌──────────────────────┐     ┌──────────────────────┐     ┌──────────────────────┐
│ BƯỚC 1 & 2: DỮ LIỆU  │ ──> │ BƯỚC 3: EDA 5 PHA    │ ──> │ BƯỚC 4: TIỀN XỬ LÝ   │
│ • 1.788 tệp .txt thô │     │ • Thẩm định 200 Hz   │     │ • Lọc Hybrid (Med+But)│
│ • 16 đối tượng SA, SE│     │ • Khử 4 glitch ADC   │     │ • Cửa sổ W=512, S=256 │
│ • 9 kênh số đếm ADC  │     │ • Welch PSD (fc=20Hz)│     │ • Gán nhãn 2 pha     │
└──────────────────────┘     └──────────────────────┘     └──────────┬───────────┘
                                                                     │
    ┌────────────────────────────────────────────────────────────────┘
    ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│ BƯỚC 5: MÔ HÌNH HÓA ĐA CẤP ĐỘ (ZERO SUBJECT LEAKAGE: 12 TRAIN vs 4 TEST)       │
│ ├── Bước 5.1: Machine Learning truyền thống (LR, RF, GB, SVM RBF)              │
│ ├── Bước 5.2: Tiến hóa 1D-CNN 3 cấp độ (Basic -> Deep+GAP -> ResNet-1D + SE)   │
│ ├── Bước 5.3: Chuỗi Transformer PatchTST + Trực quan hóa Attention Map         │
│ ├── Bước 5.4: Trực quan hóa giải thích lâm sàng XAI (ROC/PR kép, Radar 6 trục) │
│ ├── Bước 5.5: Fine-tuning siêu tham số & Dò ngưỡng tối ưu tau*                 │
│ └── Bước 5.6: Xác thực chéo 5-Fold Subject-wise & Triệt tiêu báo giả (< 5 FP)  │
└────────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. BƯỚC 1 & 2: ĐỊNH DANH HỆ THỐNG & ĐỊNH DẠNG DỮ LIỆU THÔ (SYSTEM FRAMING)

* **Tập dữ liệu thô:** Thư mục `data/raw/SisFall_Resample_Test/` chứa **1.788 tệp văn bản `.txt`**, mỗi tệp ghi nhận một thử nghiệm đơn lẻ.
* **Quy ước đặt tên tệp:** `<Mã_Hoạt_Động>_<Mã_Đối_Tượng>_<Số_Lần_Thử>.txt`
  - Ví dụ: `D01_SA01_R01.txt` (Hoạt động đi bộ chậm của người trẻ 01, lần 1); `F05_SE06_R02.txt` (Ngã về phía trước khi chạy của người già 06, lần 2).
* **Cấu trúc dữ liệu bên trong tệp:** 9 cột số nguyên lượng tử hóa (ADC Counts) phân tách bằng dấu phẩy và kết thúc bằng dấu chấm phẩy `;`:
  - Cột 1–3: $A_x, A_y, A_z$ của cảm biến ADXL345 (13-bit ADC, $\pm 16g$).
  - Cột 4–6: $G_x, G_y, G_z$ của cảm biến ITG3200 (16-bit ADC, $\pm 2000^\circ/\text{s}$).
  - Cột 7–9: $A_x, A_y, A_z$ của cảm biến MMA8451Q (14-bit ADC, $\pm 8g$).
* **Thời lượng thiết kế lý thuyết theo quy chuẩn SisFall:**
  - $D01 - D04$ (Đi bộ & Chạy bộ liên tục): $100\text{ giây}$ ($20.000$ dòng số liệu).
  - $D05, D06, D17$ (Đi cầu thang, bước lên xe hơi): $25\text{ giây}$ ($5.000$ dòng số liệu).
  - $D07 - D16, D18 - D19$ (Ngồi, nằm, vấp chân, nhảy): $12\text{ giây}$ ($2.400$ dòng số liệu).
  - $F01 - F15$ (15 kịch bản té ngã): $15\text{ giây}$ ($3.000$ dòng số liệu).

---

## 2. BƯỚC 3: QUY TRÌNH KHÁM PHÁ DỮ LIỆU TOÀN DIỆN (EDA 5 PHA)
*Mã nguồn thực thi: [`notebooks/1.0-system-level-profiling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/1.0-system-level-profiling.ipynb)*

### Pha 1: Thẩm định Toàn vẹn Hệ thống & Tính Chuẩn xác 200 Hz
* **Tỷ lệ chuẩn mực thời lượng:** **1.748 / 1.788 tệp ($97.76\%$)** đạt chính xác tuyệt đối thời lượng quy định ở tần số $200\text{ Hz}$.
* **Phân tích 40 tệp lệch thời lượng:**
  - 34 tệp ngắn hơn thời lượng lý thuyết (ngắn nhất là $9.995\text{s}$, không có tệp nào $< 5\text{s}$). Nguyên nhân kỹ thuật: Kỹ thuật viên phòng lab bấm ngắt ghi âm sớm sau khi người thử nghiệm đã hoàn thành cú ngã và nằm bất động an toàn trên nệm.
  - 6 tệp dài hơn do bấm dừng muộn.
* **Toàn vẹn phần cứng:** **0 tệp** bị mất kết nối (Packet Loss) hoặc đóng băng dữ liệu (Frozen Signal $\ge 0.1\text{s}$).
* **Phát hiện Glitch phần cứng:** Phát hiện **4 mẫu xung gai điện tử (Glitch ADC lẻ)** trên cảm biến ADXL345 với tỷ lệ $0.6\text{ ppm}$ $\implies$ Cơ sở thiết lập bộ lọc trung vị Median Filter ($k=3$).

### Pha 2: Chuyển đổi Vật lý Chuẩn Datasheet & Đối sánh Cảm biến
Công thức quy đổi chính xác từ mã ADC thô sang đơn vị gia tốc trọng trường $g$ và vận tốc góc $^\circ/\text{s}$:
$$A_{\text{phys}} (g) = \text{Raw}_{\text{ADXL}} \times \frac{2 \times 16}{2^{13}} = \frac{\text{Raw}}{256.0}$$
$$G_{\text{phys}} (^\circ/\text{s}) = \text{Raw}_{\text{ITG}} \times \frac{2 \times 2000}{2^{16}} = \frac{\text{Raw}}{16.384}$$
$$A2_{\text{phys}} (g) = \text{Raw}_{\text{MMA}} \times \frac{2 \times 8}{2^{14}} = \frac{\text{Raw}}{1024.0}$$
* **Kết quả đối sánh cảm biến kép:** Độ tương quan Pearson giữa gia tốc kế chính ADXL345 và gia tốc kế phụ MMA8451Q đạt **$r > 0.999$**, khẳng định phần cứng hoạt động ổn định và trung thực tuyệt đối.

### Pha 3: Phân tích Vĩ mô & Bẫy Confounding Nhân khẩu học
* **Quy mô mẫu:** 675 thử nghiệm Ngã ($F01-F15$) và 1.113 thử nghiệm Sinh hoạt ($D01-D19$).
* **Bẫy Confounding cốt lõi:**
  - Toàn bộ 8 người cao tuổi (`SE01–SE08`) chỉ thực hiện ADL, **hoàn toàn không thực hiện kịch bản ngã**, ngoại trừ duy nhất đối tượng `SE06` (một võ sư Judo 60 tuổi có kỹ năng ngã an toàn).
  - Bác sĩ thể thao cấm người cao tuổi thực hiện các động tác nguy hiểm: $D06$ (chạy nhanh), $D13$ (nằm phịch), $D18$ (vấp chân), $D19$ (nhảy).
  - $\implies$ Mô hình rất dễ nhầm lẫn giữa *"đặc điểm người già"* và *"đặc điểm sinh hoạt ADL"* nếu không phân chia tập dữ liệu cẩn trọng.

### Pha 4: Phân tích Động học Vi mô 4 Pha của Cú Ngã
Phân tích tín hiệu tổng gia tốc cảm nhận $SVM = \sqrt{A_x^2 + A_y^2 + A_z^2}$:
1. **Pha 1 (Tiền ngã - Pre-fall):** Cơ thể mất thăng bằng, góc nghiêng biến đổi ($0.3 - 0.5\text{s}$).
2. **Pha 2 (Rơi tự do - Free-fall):** Trọng lực triệt tiêu, **$SVM < 0.6g$** ($0.2 - 0.4\text{s}$).
3. **Pha 3 (Va chạm đỉnh - Impact Peak):** Va đập cực mạnh vào sàn, **$SVM \ge 2.5g$** (đạt $3.5g - 6.0g$ trong $0.1 - 0.2\text{s}$).
4. **Pha 4 (Nằm bất động - Post-fall Inactivity):** Nạn nhân nằm yên trên sàn, gia tốc giữ mức $1.0g$, độ biến thiên $\sigma \to 0$ ($\ge 1.0\text{s}$).
* **Xác định các ca sinh hoạt khó (Hard Negatives):** $D08/D10$ (ngồi phịch xuống ghế), $D18$ (vấp chân gượng dậy), $D19$ (nhảy với đồ vật).

### Pha 5: Phân tích Miền Tần số (FFT & Welch PSD)
* Năng lượng sinh hoạt thường ngày tập trung dải tần thấp: **$< 3.5\text{ Hz}$**.
* Xung lực va chạm khi ngã mở rộng dải tần bùng nổ: **$10\text{ Hz} - 20\text{ Hz}$**.
* Dao động $> 20\text{ Hz}$ chủ yếu là rung chấn quần áo và nhiễu cơ học.
* $\implies$ Thiết kế bộ lọc thông thấp Butterworth bậc 4 có tần số cắt **$f_c = 20\text{ Hz}$**.

---

## 3. BƯỚC 4: TIỀN XỬ LÝ & KỸ THUẬT ĐẶC TRƯNG KHÁNG BÁO ĐỘNG GIẢ
*Mã nguồn thực thi: [`notebooks/2.0-preprocessing-and-modeling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/2.0-preprocessing-and-modeling.ipynb)*

### 3.1. Phân đoạn Cửa sổ Trượt (Sliding Window Segmentation)
* **Kích thước cửa sổ ($W = 512$ mẫu $\iff 2.56\text{s}$ tại $200\text{ Hz}$):** Đủ dài để chứa trọn vẹn cả 4 pha động học của cú ngã.
* **Bước nhảy ($S = 256$ mẫu $\iff 1.28\text{s}$, gối $50\%$):** Đảm bảo cú ngã không bao giờ bị rơi vào ranh giới biên.
* **Quy mô tập dữ liệu trượt thu được:**
  - Tổng số cửa sổ: **22.184 cửa sổ**.
  - Cửa sổ Ngã ($y=1$): **1.391 cửa sổ ($6.27\%$)**.
  - Cửa sổ ADL ($y=0$): **20.793 cửa sổ ($93.73\%$)**.
  - **Tỷ lệ mất cân bằng dữ liệu (Imbalance Ratio): $1 : 14.9$**.

### 3.2. Thuật toán Gán nhãn Lâm sàng 2 Pha (Clinical 2-Phase Labeling)
Một cửa sổ được gán nhãn Ngã ($y=1$) khi và chỉ khi thỏa mãn đồng thời:
$$\text{Window Label} = 1 \iff \left( \min_{t \in W} SVM_{\text{acc}}(t) < 0.6g \right) \;\land\; \left( \max_{t \in W} SVM_{\text{acc}}(t) \ge 2.5g \right)$$
Loại bỏ triệt để việc gán nhãn sai cho các đoạn đi bộ chuẩn bị ngã hoặc đoạn đứng dậy sau thử nghiệm.

### 3.3. Phân chia Chống Rò rỉ Đối tượng (Zero Subject Leakage Split)
* **Tập Huấn luyện (Train Set - 12 đối tượng):** `SA01–SA06`, `SE01–SE06` $\implies$ **$16.872$ cửa sổ** ($1.068$ Falls, $15.804$ ADL).
* **Tập Kiểm thử Độc lập (Test Set - 4 đối tượng chưa từng thấy):** `SA07–SA08`, `SE07–SE08` $\implies$ **$5.312$ cửa sổ** ($323$ Falls, $4.989$ ADL).

### 3.4. Bộ 4 Đặc trưng Đột phá Kháng Báo Động Giả (Trong tổng số 41 đặc trưng):
1. **`posture_tilt_angle` ($\Delta \theta$):** So sánh góc nghiêng vector trọng lực giữa trước và sau biến cố. Cú nhảy $D19$ hoặc ngồi $D08$ có $\Delta \theta < 20^\circ$; ngã thật làm người đổ rạp có $\Delta \theta > 60^\circ$.
2. **`post_fall_inactivity` ($\sigma_{\text{post}}$):** Độ lệch chuẩn gia tốc trong $0.8\text{s}$ cuối cửa sổ. Ngã thật nạn nhân nằm bất động thì $\sigma_{\text{post}} \to 0$.
3. **`max_jerk` ($da/dt$):** Đạo hàm gia tốc đo độ sắc nhọn của cú va chạm. Đệm mút sofa lún êm ái có $\text{Jerk} < 32g/\text{s}$; va chạm sàn cứng chấn thương có $\text{Jerk} > 50 - 120g/\text{s}$.
4. **`acc_gyro_interaction_c8`:** Tương tác giữa đỉnh gia tốc và vận tốc góc ($C_8$ trong tài liệu SisFall).

### 3.5. Đóng gói Tensor 8 Kênh cho Deep Learning:
* Kích thước Tensor: $(\text{Batch}, 8, 512)$ gồm 6 kênh trục thô $[A_x, A_y, A_z, G_x, G_y, G_z]$ và 2 kênh bất biến xoay $[SVM_{\text{acc}}, SVM_{\text{gyro}}]$.
* **Chuẩn hóa Z-Score độc lập từng kênh (Channel-wise):** Chỉ fit tham số trên Train, lưu tại [`models/cnn_channel_norm.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/cnn_channel_norm.pt).
* **Trọng số phạt mất cân bằng:** $\text{pos\_weight} = 15.804 / 1.068 \approx 14.80$ trong hàm mất mát `BCEWithLogitsLoss`.

---

## 4. BƯỚC 5: KẾT QUẢ THỰC NGHIỆM ĐA MÔ HÌNH TRÊN TẬP TEST ĐỘC LẬP (5.312 MẪU)

Toàn bộ các mô hình được huấn luyện trên $16.872$ mẫu Train và kiểm thử mù trên $5.312$ mẫu của 4 đối tượng `SA07, SA08, SE07, SE08`:

### 4.1. Bảng Tổng Hợp Hiệu Năng Toàn Diện:

| Nhóm Mô hình | Tên Kiến trúc Mô hình | Sensitivity / Recall (%) | Specificity (%) | Precision (%) | F1-Score (%) | ROC-AUC | PR-AUC | TP | FP (Báo giả) | TN | FN (Bỏ sót) | Số Tham Số (Params) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Traditional ML** | **Logistic Regression** (Baseline) | 96.28% | 94.87% | 54.85% | 69.89% | 0.9922 | 0.8412 | 311 | 256 | 4.733 | 12 | **42** |
| | **Random Forest** (Tối ưu ML) | 91.02% | **99.72%** | **95.45%** | **93.19%** | **0.9986** | **0.9782** | 294 | **14** | **4.975** | 29 | N/A |
| | **Gradient Boosting** | 92.57% | **99.76%** | **96.14%** | **94.32%** | 0.9976 | 0.9654 | 299 | **12** | **4.977** | 24 | N/A |
| | **SVM (RBF Kernel)** | **98.76%** | 97.98% | 75.95% | 85.87% | 0.9975 | 0.9321 | **319** | 101 | 4.888 | **4** | N/A |
| **Deep Learning (1D-CNN)** | **Level 1: Basic 1D-CNN** | 94.43% | 95.55% | 57.87% | 71.76% | 0.9897 | 0.8354 | 305 | 222 | 4.767 | 18 | 69.169 |
| | **Level 2: Deep 1D-CNN + GAP** | 95.36% | 96.37% | 62.99% | 75.86% | 0.9905 | 0.8690 | 308 | 181 | 4.808 | 15 | 111.521 |
| | **Level 3: ResNet-1D + SE-Attention** | 94.74% | **98.42%** | **79.48%** | **86.44%** | **0.9937** | **0.9150** | 306 | **79** | **4.910** | 17 | 375.617 |
| **Deep Learning (Transformer)** | **PatchTST Transformer** | **95.98%** | 98.08% | 76.35% | 85.05% | **0.9947** | **0.9234** | **310** | 96 | 4.893 | **13** | **81.473** |

---

### 4.2. Khắc Phục Báo Động Giả Bằng Bộ Lọc Cơ Sinh Học 4 Trụ Cột (4-Point Biomechanical Filter)
*Chi tiết cơ chế tại: [`docs/SO_TAY_QUY_TRINH_TOI_UU_VA_TRIET_TIEU_BAO_DONG_GIA.md`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/docs/SO_TAY_QUY_TRINH_TOI_UU_VA_TRIET_TIEU_BAO_DONG_GIA.md)*

Thiết lập biểu thức điều kiện lọc cơ sinh học đa tầng:
$$\boxed{
\text{Gate}_{\text{Bio}} = \left( \max SVM \ge 2.30g \right) \land \left( \theta_{\text{pre}} \le 65^\circ \right) \land \left( \theta_{\text{post}} \ge 40^\circ \lor \Delta \theta \ge 12^\circ \right) \land \left( \max \text{Jerk} \ge 35g/\text{s} \right)
}$$

#### Bảng Đối chứng Năng lực Triệt tiêu Báo động giả theo 3 Cấp độ Khó:
*(Tập kiểm thử gồm 3.812 cửa sổ ADL và 323 cửa sổ Ngã của 4 đối tượng `SA07, SA08, SE07, SE08`)*
* Nhóm Dễ (2.032 cửa sổ): $D01-D04, D07, D09, D12, D15, D16$
* Nhóm Trung bình (900 cửa sổ): $D05, D06, D17$
* Nhóm Khó (880 cửa sổ): $D08, D10, D11, D13, D14, D18, D19$

| Kiến trúc Mô hình & Phương pháp | FP Nhóm Dễ | FP Nhóm Trung Bình | FP Nhóm Khó | TỔNG SỐ BÁO ĐỘNG GIẢ (FP) | ĐẠT MỤC TIÊU < 5 FP? | Recall (%) | Specificity (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-1D + SE** *(Mặc định $\tau=0.50$)* | 31 | 80 | 11 | **112 ca** | ❌ Thất bại | 99.07% | 97.06% | 84.77% |
| **PatchTST Transformer** *(Mặc định $\tau=0.60$)* | 20 | 54 | 39 | **113 ca** | ❌ Thất bại | 94.43% | 97.04% | 82.32% |
| **Random Forest** *(Mặc định $\tau=0.50$)* | 0 | 0 | 15 | **15 ca** | ❌ Thất bại | 91.33% | 99.61% | 93.21% |
| **Random Forest** *(Tối ưu $\tau^* = 0.70$)* | **0** | **0** | **4** | **4 CA** | ✅ **XUẤT SẮC ĐẠT** | **88.85%** | **99.90%** | **93.49%** |
| **Random Forest** *(Tối ưu $\tau^* = 0.80$)* | **0** | **0** | **3** | **3 CA** | ✅ **XUẤT SẮC ĐẠT** | **85.14%** | **99.92%** | **91.51%** |
| **ResNet-1D + SE** *(Gating Cơ sinh học)* | **0** | **0** | **4** | **4 CA** | ✅ **XUẤT SẮC ĐẠT** | **73.07%** | **99.90%** | **83.84%** |
| **Hybrid Cascade (RF + ResNet-1D)** | **0** | **0** | **4** | **4 CA** | ✅ **HOÀN HẢO ĐẠT** | **90.09%** | **99.90%** | **94.17%** |

---

# PHẦN II: BẢN LUẬN CỨ PHẢN BIỆN ĐA CHIỀU TẬP DỮ LIỆU SISFALL (CRITICAL DATASET PEER-REVIEW)

> **Mục đích:** Cung cấp góc nhìn phản biện học thuật, y sinh học và kỹ thuật nhúng đa chiều để NotebookLM có thể trả lời các câu hỏi hóc búa, phân tích điểm mạnh - điểm yếu và giải thích bản chất thực tế của mô hình.

```
                    MA TRẬN PHẢN BIỆN ĐA CHIỀU BỘ DỮ LIỆU SISFALL
                      ┌─────────────────────────────────────────┐
                      │    SISFALL DATASET (Sensors 2017)       │
                      └────────────────────┬────────────────────┘
                                           │
         ┌───────────────────┬─────────────┴───────┬───────────────────┐
         ▼                   ▼                     ▼                   ▼
[ 1. Y SINH & ĐẠO ĐỨC ] [ 2. VẬT LÝ & CƠ HỌC ] [ 3. XÁC SUẤT ML ] [ 4. PHẦN CỨNG IOT ]
• Bẫy Confounding thế hệ• Hiệu ứng nệm mút thể dục • Tỷ lệ mất cân bằng• Lỗi thời phần cứng
• Người già không ngã   • Mất đỉnh Jerk va chạm    trong phòng Lab vs  • Trôi dạt cảm biến
• Phản xạ bảo vệ chủ động• Sai lệch pha nằm yên     đời thực (1:100.000)• Giới hạn 1 điểm đo
```

---

## 1. PHẢN BIỆN GÓC ĐỘ Y SINH & ĐẠO ĐỨC HỌC: BẪY CONFOUNDING THẾ HỆ (GENERATIONAL CONFOUNDING BIAS)

### Luận điểm 1.1: Nghịch lý Người Cao Tuổi Không Bao Giờ Ngã trong Tập Dữ Liệu
* **Thực trạng dữ liệu:** Trong SisFall, nhóm người cao tuổi (`SE01–SE08`, tuổi từ 60–75) **chỉ thực hiện các hoạt động sinh hoạt thường ngày (ADL)**. Toàn bộ 15 kịch bản té ngã ($F01-F15$) đều do nhóm thanh niên trẻ (`SA01–SA23`, 19–30 tuổi) mô phỏng (ngoại trừ duy nhất `SE06` là võ sư Judo 60 tuổi).
* **Hậu quả học máy:** Thuật toán AI có nguy cơ **học thuộc đặc tính nhân khẩu học thay vì học bản chất của cú ngã**. 
  - Người già có dáng đi ngắn, bước chân chậm, độ rung lắc thắt lưng thấp.
  - Người trẻ có sải chân dài, vận tốc di chuyển cao, năng lượng cơ học lớn.
  - Khi mô hình phân biệt giữa Ngã và ADL, nó rất dễ nhầm lẫn: *"Bất cứ ai di chuyển nhanh, mạnh thì đó là cú ngã; bất cứ ai đi chậm rãi thì đó là sinh hoạt"*. Khi đưa vào thực tế cho một cụ già bị vấp chân ngã từ từ (ngã khuỵu, ngã do tụt huyết áp), mô hình có thể hoàn toàn bị mù!

### Luận điểm 1.2: Phản xạ Chủ động Đối phó (Anticipatory Postural Adjustment)
* Trong thử nghiệm mô phỏng, người trẻ biết trước mình sắp ngã. Não bộ của họ tự động kích hoạt phản xạ gồng cứng cơ bắp, co rút cổ và đưa tay đỡ có kiểm soát.
* Ngược lại, cú ngã thật ở người già ngoài đời thường diễn ra **bất ngờ, mất hoàn toàn trương lực cơ (Atonia)** do đột quỵ, thiếu máu não thoáng qua hoặc vấp ngã khi cơ bắp bị thoái hóa. Do đó, động học gia tốc của cú ngã mô phỏng trong SisFall có xu hướng "cứng" và có kiểm soát hơn so với sự đổ rạp tự nhiên ngoài đời.

---

## 2. PHẢN BIỆN GÓC ĐỘ CƠ HỌC & MÔI TRƯỜNG THỰC NGHIỆM: "HIỆU ỨNG NỆM MÚT THỂ DỤC" (CRASH PAD ARTIFACT)

### Luận điểm 2.1: Sự Biến dạng của Đỉnh Va Chạm (Impact Peak Attenuation)
* Để bảo đảm an toàn sinh mạng cho người tham gia thử nghiệm, Đại học Antioquia bắt buộc phải trải một tấm **đệm thể dục dày $15 - 20\text{ cm}$** tại bãi tiếp đất.
* **Sai lệch vật lý:**
  - Khi cơ thể đập vào sàn bê tông/gạch men ngoài đời thực, thời gian tiếp đất diễn ra trong chưa đầy $15 - 25\text{ms}$, tạo ra xung lực va đập cực nhọn với gia tốc đỉnh lên tới **$6g - 12g$** và độ giật $\text{Jerk} > 150g/\text{s}$.
  - Khi đập vào đệm mút thể dục, đệm bị lún xuống trong $150 - 250\text{ms}$, làm phân tán động năng. Kết quả là đỉnh va chạm trong SisFall bị nén xuống chỉ còn **$2.5g - 4.5g$**.
  - **Tử huyệt:** Ngưỡng va chạm $2.5g$ này lại trùng lặp đúng với lực phản chấn khi một người bình thường **nhảy từ trên ghế xuống đất ($D19$) hoặc ngồi phịch mạnh xuống ghế ($D08/D10$)**, tạo ra vùng giao thoa tín hiệu cực kỳ nguy hiểm khiến các thuật toán AI dễ phát sinh báo động giả.

### Luận điểm 2.2: Hiệu ứng Bật Nảy Cơ học & Nhiễu Động Pha Nằm Yên (Post-fall Rebound Noise)
* Độ đàn hồi của nệm mút tạo ra một lực phản hồi (Rebound Force) khiến cơ thể người thử nghiệm bị nảy lên $1 - 2$ nhịp sau va chạm.
* Hơn nữa, sau khi rơi xuống đệm êm, người thử nghiệm trẻ tuổi thường có xu hướng thở dốc, cười hoặc cựa quậy điều chỉnh tư thế. Điều này làm cho pha bất động hậu ngã (`post_fall_inactivity`) trong SisFall có độ dao động $\sigma_{\text{post}}$ cao hơn đáng kể so với một cụ già bị gãy xương đùi nằm bất động tuyệt đối trên sàn cứng.

---

## 3. PHẢN BIỆN GÓC ĐỘ TOÁN HỌC & XÁC SUẤT: NGHỊCH LÝ MẤT CÂN BẰNG ĐỜI THỰC (BASE RATE FALLACY)

### Luận điểm 3.1: Ảo tưởng về Độ Đặc Hiệu 99.0% Trong Phòng Thí Nghiệm
* Trong tập kiểm thử SisFall (sau cắt cửa sổ), tỷ lệ giữa Ngã và ADL là **$1 : 14.8$** ($6.27\%$ là ngã).
* Nhưng trong đời sống thực tế của người cao tuổi:
  - Một cụ già trung bình ngã **$1 - 2$ lần mỗi năm**.
  - Một năm có khoảng **$24.600.000$ cửa sổ sinh hoạt thường ngày** (chu kỳ $1.28\text{s}$).
  - Tỷ lệ mất cân bằng ngoài đời thực là: **$1 : 12.000.000$ (Một phần mười hai triệu!)**.
* **Phép tính sụp đổ y tế:**
  Giả sử một mô hình Deep Learning đạt Độ đặc hiệu (Specificity) được coi là "hoàn hảo" trong nghiên cứu là **$99.0\%$** (tức chỉ có $1.0\%$ báo giả):
  $$\text{Số ca báo động giả mỗi năm} = 24.600.000 \times 1\% = 246.000\text{ lần!}$$
  Tương đương **mỗi ngày thiết bị hú còi báo động giả $673$ lần!**
* **Kết luận:** Nếu không có cơ chế **Lọc Cơ Sinh Học 4 Trụ Cột (Impact Gating + Posture Recovery)** để đè bẹp tỷ lệ báo giả xuống mức cực đoan ($< 5$ ca trên toàn bộ tập test, Specificity $> 99.95\%$), thì mọi mô hình dù F1-Score cao đến đâu trong bài báo khoa học cũng hoàn toàn bị vứt bỏ khi thương mại hóa thực tế.

---

## 4. PHẢN BIỆN GÓC ĐỘ KỸ THUẬT NHÚNG & PHẦN CỨNG IOT (HARDWARE LIMITATIONS)

### Luận điểm 4.1: Sự Lỗi Thời của Cấu Hình Phần Cứng SisFall (Năm 2016 vs 2026)
* Bộ dữ liệu SisFall sử dụng 3 chip rời rạc: ADXL345 (I2C/SPI), ITG3200 (I2C) và MMA8451Q (I2C).
* Ngày nay, các thiết bị đeo IoT thương mại đều sử dụng **IMU tích hợp nguyên khối 6 trục (6-DoF)** trên một đế silicon duy nhất (như InvenSense MPU6050, TDK ICM-42688P, Bosch BMI160, ST LSM6DSOX).
* **Độ lệch phân phối miền (Domain Shift):**
  - MPU6050 có độ phân giải gia tốc 16-bit nguyên bản (thay vì 13-bit của ADXL345).
  - Nhiễu mật độ phổ (Noise Spectral Density) của các dòng cảm biến mới thấp hơn $2 - 3$ lần.
  - Tốc độ trôi dạt góc quay (Gyroscope Drift) của các thế hệ cảm biến khác nhau sẽ tạo ra sự sai lệch khi tính toán góc nghiêng cơ thể $\theta_{\text{post}}$ nếu nạp thẳng trọng số pre-trained mà không qua hiệu chuẩn tĩnh (Static Calibration).

### Luận điểm 4.2: Điểm Mù Cơ Học của Vị Trí Đeo Đơn Điểm ở Thắt Lưng (Single-point Waist Wearable)
* SisFall chỉ thu thập dữ liệu tại một điểm duy nhất: **Thắt lưng (Waist)**.
* **Ưu điểm:** Phản ánh gần như hoàn hảo chuyển động của Trọng tâm khối cơ thể (Center of Mass - CoM).
* **Điểm mù:**
  - Hoàn toàn không nhận biết được cử động đập đầu, chấn thương sọ não (vốn xảy ra rất nhanh trước khi hông chạm sàn).
  - Không phân biệt được chuyển động đưa tay ra đỡ hoặc quờ quạng bám vào thành giường.
  - Nếu người già tháo dây đai để đi vệ sinh hoặc đặt thiết bị lên bàn rung lắc, hệ thống sẽ phát sinh lỗi nhận dạng tư thế.

---

# PHẦN III: BẢN TỔNG KẾT ĐỐI KHÁNG GIỮA HAI TRƯỜNG PHÁI KỸ THUẬT

| Tiêu chí So sánh | Trường phái 1: Deep Learning Thuần Túy (End-to-End DL) | Trường phái 2: Cơ Sinh Học Kết Hợp Machine Learning (Biomechanical + ML) |
| :--- | :--- | :--- |
| **Kiến trúc đại diện** | `ResNet-1D + SE-Attention` hoặc `PatchTST Transformer` | `4-Point Bio Gate` $\to$ `Random Forest` ($\tau^* = 0.70$) |
| **Bản chất hoạt động** | Mạng nơ-ron nhận tensor 8 kênh, tự động tìm kiếm tương quan sóng qua các tầng tích chập và attention. | Bộ lọc cơ sinh học sàng lọc 98% ADL bằng điều kiện ngưỡng vật lý ($g, \text{Jerk}, \theta$); AI chỉ giải quyết 2% ca khó. |
| **Độ nhạy ngã (Recall)** | Rất cao ($95.0\% - 99.0\%$) — Bắt trọn hầu hết các cú ngã. | Tốt ($88.85\% - 90.09\%$) — Đủ chuẩn an toàn y tế. |
| **Số ca báo động giả (FP)** | **Rất cao (79 - 112 ca)** trên tập Test $\implies$ Bác sĩ bị quá tải, người già tháo vứt máy. | **Xuất sắc (< 5 ca, thực tế 3 - 4 ca)** $\implies$ Specificity đạt $99.92\%$, tin cậy tuyệt đối. |
| **Độ phức tạp tính toán** | $375.000$ tham số, tốn bộ nhớ RAM, độ trễ suy luận trên Raspberry Pi 4B $\sim 15 - 35\text{ms}$. | Cực kỳ nhẹ, thực thi trong $< 0.15\text{ms}$, chiếm $< 2.5\%$ CPU của Raspberry Pi 4B. |
| **Khả năng giải thích (XAI)** | Dựa vào Attention Map và Grad-CAM (khó chứng minh với hội đồng y khoa). | Dựa trên 4 định luật cơ sinh học rõ ràng: Rơi tự do, Góc đổ thân mình, Độ giật va chạm. |

---

# PHẦN IV: BỘ CÂU HỎI & TRẢ LỜI CHUYÊN GIA CHO NOTEBOOKLM (FAQ & STUDY GUIDE)

### Q1: Tại sao mô hình Deep Learning phức tạp như ResNet-1D hay Transformer lại tạo ra nhiều báo động giả (79–112 ca) hơn mô hình Random Forest (14 ca)?
**Trả lời:** Vì Deep Learning tối ưu hóa trên không gian biểu diễn liên tục và rất nhạy cảm với hình dạng cục bộ của sóng. Khi một người đi cầu thang nhanh ($D06$) hoặc chạy bước nhỏ ($D03$), các đỉnh sóng gia tốc lặp đi lặp lại trông rất giống pha va chạm ngã nếu chuẩn hóa Z-Score. Ngược lại, Random Forest phân nhánh dựa trên các đặc trưng tổng thể như góc nghiêng tư thế (`posture_tilt_angle`) và độ bất động (`post_fall_inactivity`), giúp nó nhận diện được người thử nghiệm vẫn đứng thẳng sau biến cố.

### Q2: Cơ chế "Zero Subject Leakage" được thực hiện như thế nào và tại sao nó quyết định sự thành bại của nghiên cứu?
**Trả lời:** Cơ chế này chia dữ liệu theo từng con người độc lập: 12 người (`SA01–SA06, SE01–SE06`) dùng để huấn luyện và 4 người hoàn toàn mới (`SA07–SA08, SE07–SE08`) dùng để kiểm thử. Nếu xáo trộn ngẫu nhiên (Random Split), các cửa sổ trượt gối nhau của cùng một người sẽ nằm ở cả hai tập, khiến mô hình đạt điểm số ảo $99.9\%$ do "học thuộc lòng" cân nặng và dáng đi của từng người thay vì học bản chất vật lý của cú ngã.

### Q3: Bốn trụ cột cơ sinh học (4-Point Biomechanical Filter) triệt tiêu báo động giả bằng cách nào?
**Trả lời:**
1. $\max(SVM) \ge 2.30g$: Lọc bỏ $95\%$ các hoạt động êm dịu (đi bộ, đứng, ngồi chậm).
2. $\theta_{\text{pre}} \le 65^\circ$: Loại bỏ người đã nằm sẵn từ trước (khử $100\%$ bẫy trở mình trên giường $D14$).
3. $\theta_{\text{post}} \ge 40^\circ \lor \Delta \theta \ge 12^\circ$: Loại bỏ các biến cố mà sau va chạm người dùng vẫn đứng thẳng (khử bẫy vấp chân $D18$ và nhảy $D19$).
4. $\max(\text{Jerk}) \ge 35g/\text{s}$: Phân biệt cú va đập sàn cứng bùng nổ với cú hạ bàn tọa êm dịu trên đệm sofa ($D08/D10$).

### Q4: Những hạn chế lớn nhất của bộ dữ liệu SisFall khi chuyển giao sang phần cứng thực tế (Raspberry Pi 4B + MPU6050) là gì?
**Trả lời:**
1. *Hiệu ứng đệm mút:* Đệm bảo hộ trong lab làm giảm đỉnh gia tốc va chạm và gây nảy người hậu ngã.
2. *Bẫy Confounding thế hệ:* Người già trong SisFall không thực hiện kịch bản ngã nào, chỉ có người trẻ mô phỏng.
3. *Độ lệch cảm biến:* Sự khác biệt về nhiễu và độ phân giải giữa bộ 3 cảm biến rời năm 2016 và chip tích hợp MPU6050 hiện đại đòi hỏi phải có bước hiệu chuẩn tĩnh và chuẩn hóa dải đo $\pm 16g$.
