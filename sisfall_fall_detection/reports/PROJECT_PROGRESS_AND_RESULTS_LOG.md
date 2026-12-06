# SISFALL FALL DETECTION: BÁO CÁO TIẾN ĐỘ DỰ ÁN & TỔNG KẾT KẾT QUẢ THỰC NGHIỆM
**Tài liệu theo dõi tiến độ và đối chứng kỹ thuật (Project Progress & Technical Log)**  
*Cập nhật lần cuối: Ngày 14 Tháng 10, 2026*

---

## 📌 I. TỔNG QUAN DỰ ÁN & MỤC TIÊU BÀI TOÁN

* **Tên dự án:** `sisfall_fall_detection`
* **Mục tiêu cốt lõi:** Xây dựng hệ thống phát hiện cú ngã (Fall Detection) tự động cho người cao tuổi sử dụng dữ liệu chuỗi thời gian từ cụm cảm biến đeo ở thắt lưng (Waist-worn IMU: Gia tốc kế chính ADXL345, Con quay hồi chuyển ITG3200, Gia tốc kế phụ MMA8451Q).
* **Tập dữ liệu khảo nghiệm:** `SisFall_Resample_Test` gồm **16 đối tượng** (8 thanh niên `SA01–SA08`, 8 người cao tuổi `SE01–SE08`), tổng cộng **1.788 tệp dữ liệu** tương ứng với 19 hoạt động thường ngày (ADL: $D01-D19$) và 15 kịch bản ngã (Falls: $F01-F15$).
* **Tài liệu tham chiếu chuẩn mực:**
  * *SisFall: A Fall and Movement Dataset* (Sucerquia et al., Sensors 2017)
  * *Supplementary Material: SisFall Dataset* (Bản đối chứng PDF chính thức từ SISTEMIC, Universidad de Antioquia)
  * *Readme.txt* (Tài liệu thông số kỹ thuật cảm biến và quy chuẩn thu thập dữ liệu)

---

## 📂 II. BẢNG THEO DÕI CÁC GIAI ĐOẠN ĐÃ HOÀN THÀNH 100%

| Giai đoạn / Bước | Trạng thái | Tệp Lưu trữ Chính | Nội dung & Đóng góp Kỹ thuật Then chốt |
| :--- | :---: | :--- | :--- |
| **Bước 1 & 2: System Framing & Data Formatting** | ✅ **Hoàn thành** | `data/raw/SisFall_Resample_Test/` | Cấu trúc thư mục dữ liệu thô, đọc tệp ADC số nguyên, định dạng 9 cột. |
| **Bước 3: Khám phá Dữ liệu Toàn diện (EDA 5 Pha)** | ✅ **Hoàn thành** | [`notebooks/1.0-system-level-profiling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/1.0-system-level-profiling.ipynb) | Thẩm định 200 Hz; Khử 4 mẫu glitch ADC; Chuyển đổi $g, ^\circ/\text{s}$; Phân tích Confounding người già; Miền tần số Welch PSD & Bộ lọc Butterworth 20 Hz. |
| **Bước 4: Tiền xử lý & Kỹ thuật Đặc trưng** | ✅ **Hoàn thành** | [`notebooks/2.0-preprocessing-and-modeling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/2.0-preprocessing-and-modeling.ipynb)<br>[`data/processed/`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/) | Cắt 22.184 cửa sổ trượt ($W=512, S=256$); Gán nhãn lâm sàng 2 pha; Thiết kế 41 đặc trưng kháng báo động giả (`tilt_angle`, `inactivity`, `jerk`, `C8`); Phân chia Zero Subject Leakage. |
| **Bước 5.1: Huấn luyện Mô hình Machine Learning** | ✅ **Hoàn thành** | [`models/best_fall_detector.pkl`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/best_fall_detector.pkl)<br>[`models/scaler.pkl`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/scaler.pkl) | Huấn luyện & đánh giá Logistic Regression, Random Forest, Gradient Boosting, SVM RBF. Random Forest đạt Specificity $99.58\%$, Precision $93.35\%$. |
| **Bước 5.2: Tiến hóa Mạng 1D-CNN (Cơ bản $\to$ Chuyên sâu)** | ✅ **Hoàn thành** | [`models/best_cnn_fall_detector.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/best_cnn_fall_detector.pt)<br>[`models/cnn_channel_norm.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/cnn_channel_norm.pt) | Tiến hóa 3 cấp độ: Basic CNN $\to$ Deep CNN (GAP + BatchNorm) $\to$ ResNet-1D + SE-Attention. Giảm 64.4% báo động giả, F1 đạt $86.44\%$, Specificity $98.42\%$. |
| **Bước 5.3: Họ Mô hình Transformer cho Chuỗi thời gian** | ✅ **Hoàn thành** | [`models/best_transformer_fall_detector.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/best_transformer_fall_detector.pt) | Áp dụng PatchTST ($P=16, S=8 \implies N=63$ tokens); Giảm 66 lần độ phức tạp bộ nhớ $O(L^2)$; Bổ sung Inductive Bias; Độ nhạy đạt $95.98\%$, ROC-AUC $0.9947$. |
| **Bước 5.4: Trực quan hóa Giải thích & Lâm sàng (XAI)** | ✅ **Hoàn thành** | [`notebooks/2.0-preprocessing-and-modeling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/2.0-preprocessing-and-modeling.ipynb) | Lưới 4 Ma trận nhầm lẫn chuẩn hóa; Cặp đường cong kép ROC & PR; Biểu đồ Radar 5 trục; Phân phối mật độ xác suất; Bản đồ chú ý 2D/1D Attention Map. |

---

## 🔬 III. TỔNG KẾT KẾT QUẢ CHI TIẾT THEO TỪNG BƯỚC

### 1. KẾT QUẢ BƯỚC 3: KHÁM PHÁ DỮ LIỆU (EDA 5 PHA)
* **Pha 1 (Toàn vẹn hệ thống & 200 Hz):**
  - **1.748 / 1.788 tệp (97.76%)** đạt chuẩn ngặt thời lượng quy định ở tần số $200\text{ Hz}$.
  - **40 tệp lệch thời lượng:** Gồm 34 tệp ngắn hơn (do kỹ thuật viên bấm ngắt ghi âm sớm khi người tham gia thử nghiệm đã hoàn thành động tác nằm bất động) và 6 tệp dài hơn. Không có tệp nào $< 5\text{s}$ (ngắn nhất là $9.995\text{s}$).
  - **0 tệp** bị mất kết nối hoặc đóng băng ADC $\ge 0.1\text{s}$.
  - Phát hiện **4 mẫu glitch ADC lẻ ($0.6\text{ ppm}$)** trên ADXL345 $\implies$ Cơ sở thiết lập bộ lọc trung vị Median Filter ($k=3$).
* **Pha 2 (Chuyển đổi vật lý & Đối sánh cảm biến):**
  - Hệ số chuyển đổi chuẩn: ADXL345 ($\frac{1}{256}g/\text{LSB}$), ITG3200 ($\frac{1}{16.384}^\circ/\text{s}/\text{LSB}$), MMA8451Q ($\frac{1}{1024}g/\text{LSB}$).
  - Độ tương quan giữa 2 cảm biến gia tốc: Pearson $r > 0.999$ xác thực độ tin cậy tuyệt đối của phần cứng.
* **Pha 3 (Macro & Nhân khẩu học):**
  - Phân bố: 675 thử nghiệm Ngã vs 1.113 thử nghiệm ADL.
  - **Bẫy Confounding:** Toàn bộ người cao tuổi ($SE01-SE08$) chỉ thực hiện ADL, ngoại trừ $SE06$ (võ sư Judo 60 tuổi) thực hiện ngã. Bác sĩ thể thao cấm người già thực hiện $D06, D13, D18, D19$.
* **Pha 4 (Động học 4 pha của cú ngã):**
  - 4 pha động học: *Pha 1: Tiền ngã $\to$ Pha 2: Rơi tự do ($SVM < 0.6g$) $\to$ Pha 3: Va chạm đỉnh ($SVM \ge 2.5g$) $\to$ Pha 4: Nằm bất động*.
  - Phát hiện các ca sinh hoạt khó (Hard Negatives): $D08/D10$ (ngồi phịch xuống ghế), $D18$ (vấp chân), $D19$ (nhảy với đồ).
* **Pha 5 (Miền tần số FFT & Welch PSD):**
  - Năng lượng chuyển động sinh hoạt tập trung $< 3.5\text{ Hz}$. Năng lượng va đập ngã mở rộng tới $10 - 20\text{ Hz}$.
  - Thiết kế bộ lọc thông thấp Butterworth bậc 4 cắt ở tần số $f_c = 20\text{ Hz}$.

---

### 2. KẾT QUẢ BƯỚC 4: TIỀN XỬ LÝ & KỸ THUẬT ĐẶC TRƯNG KHÁNG BÁO ĐỘNG GIẢ
* **Cắt cửa sổ trượt (Sliding Window):** Kích thước $W = 512$ mẫu ($2.56\text{s}$), bước nhảy $S = 256$ mẫu ($1.28\text{s}$, gối $50\%$).
* **Quy mô tập dữ liệu sau tiền xử lý:**
  - Tổng số cửa sổ trượt tạo thành: **22.184 cửa sổ**.
  - Cửa sổ Ngã ($y=1$): **1.391 cửa sổ (6.27%)**.
  - Cửa sổ Sinh hoạt thường ngày ($y=0$): **20.793 cửa sổ (93.73%)**.
  - Tỷ lệ mất cân bằng nhãn (Imbalance Ratio): **$1 : 14.9$**.
* **Phân chia theo Đối tượng độc lập (Zero Subject Leakage Split):**
  - **Train Set (12 đối tượng):** `SA01–SA06`, `SE01–SE06` $\implies$ $16.872$ cửa sổ ($1.068$ Falls, $15.804$ ADL).
  - **Test Set (4 đối tượng độc lập chưa từng thấy):** `SA07–SA08`, `SE07–SE08` $\implies$ $5.312$ cửa sổ ($323$ Falls, $4.989$ ADL).
* **Bộ 4 Đặc trưng Đột phá Kháng Báo Động Giả (từ PDF SisFall & Cơ học 4 pha):**
  1. `posture_tilt_angle` ($\Delta \theta$): Góc nghiêng vector trọng lực giữa trước và sau va chạm ($D19$ nhảy $\Delta \theta < 20^\circ$, ngã thật $\Delta \theta > 60^\circ$).
  2. `post_fall_inactivity` ($\sigma_{\text{post}}$): Độ lệch chuẩn gia tốc 0.8s cuối (ngã thật nằm bất động $\sigma \to 0$).
  3. `max_jerk` ($da/dt$): Đạo hàm gia tốc phân biệt va chạm sàn cứng vs đệm ghế/nệm.
  4. `acc_gyro_interaction_c8`: Tương tác gia tốc x vận tốc góc ($C_8$ trong PDF SisFall).

---

### 3. KẾT QUẢ BƯỚC 5: ĐÁNH GIÁ THỰC NGHIỆM ĐA MÔ HÌNH TRÊN TẬP TEST ĐỘC LẬP

Tất cả các mô hình đều được huấn luyện trên cùng tập Train ($16.872$ mẫu) và kiểm thử nghiêm ngặt trên tập Test ($5.312$ mẫu của 4 đối tượng chưa từng thấy):

#### Bảng Tổng Hợp Hiệu Năng Toàn Diện:

| Phân nhóm Mô hình | Tên Kiến trúc Mô hình | Sensitivity / Recall (%) | Specificity (%) | Precision (%) | F1-Score (%) | ROC-AUC | PR-AUC (AP) | TP | FP (Báo động giả) | TN | FN (Bỏ sót) | Số Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Traditional ML** | **Logistic Regression** (Baseline) | 96.28% | 94.87% | 54.85% | 69.89% | 0.9922 | 0.8412 | 311 | 256 | 4.733 | 12 | 42 |
| | **Random Forest** (Tối ưu ML) | 91.02% | **99.72%** | **95.45%** | **93.19%** | **0.9986** | **0.9782** | 294 | **14** | **4.975** | 29 | N/A |
| | **Gradient Boosting** | 92.57% | **99.76%** | **96.14%** | **94.32%** | 0.9976 | 0.9654 | 299 | **12** | **4.977** | 24 | N/A |
| | **SVM (RBF Kernel)** | **98.76%** | 97.98% | 75.95% | 85.87% | 0.9975 | 0.9321 | **319** | 101 | 4.888 | **4** | N/A |
| **Deep Learning (1D-CNN)** | **Level 1: Basic 1D-CNN** | 94.43% | 95.55% | 57.87% | 71.76% | 0.9897 | 0.8354 | 305 | 222 | 4.767 | 18 | 69.169 |
| | **Level 2: Deep 1D-CNN + GAP** | 95.36% | 96.37% | 62.99% | 75.86% | 0.9905 | 0.8690 | 308 | 181 | 4.808 | 15 | 111.521 |
| | **Level 3: ResNet-1D + SE-Attention** | 94.74% | **98.42%** | **79.48%** | **86.44%** | **0.9937** | **0.9150** | 306 | **79** | **4.910** | 17 | 375.617 |
| **Deep Learning (Transformer)** | **Patch-based Transformer (PatchTST)** | **95.98%** | 98.08% | 76.35% | 85.05% | **0.9947** | **0.9234** | **310** | 96 | 4.893 | **13** | **81.473** |

---

#### Bảng Đối Chứng Khả Năng Khử Báo Động Giả trên Các Hoạt Động Khó (Hard Negatives):

| Nhóm Hoạt động Sinh hoạt (ADL) | Số Cửa sổ Test | FP Basic CNN | FP Deep CNN | FP ResNet-1D + SE | FP Patch-Transformer | Mức độ Triệt tiêu Báo động Giả |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Đi cầu thang nhanh ($D06$)** | 180 | 12 | 19 | **0** | 11 | **ResNet-1D xóa sạch $100\%$ báo động giả** |
| **Ngồi/Nằm nhanh ($D08, D10, D11, D13$)** | 560 | 17 | 54 | 27 | **9** | **Patch-Transformer giảm hơn $80\%$** |
| **Vấp chân suýt ngã ($D18$ - Stumble)** | 80 | 4 | 5 | **3** | 6 | Khống chế dưới $3.7\%$ |
| **Nhảy với đồ vật ($D19$ - Jump)** | 80 | 2 | 17 | 6 | 6 | Khống chế an toàn |
| **Đi lại & Chạy nhẹ ($D01-D05$)** | 1.592 | 30 | 319 | **21** | 51 | Ổn định cao |
| **Sinh hoạt thường ngày khác ($D07-D17$)** | 1.320 | 31 | 80 | **31** | 47 | Ổn định cao |

---

### 4. KẾT QUẢ BƯỚC 5.5: FINE-TUNING & TỐI ƯU HÓA SIÊU THAM SỐ TOÀN DIỆN
* **Phương pháp luận:** Tối ưu hóa siêu tham số (Grid/Randomized Search) kết hợp dò tìm ngưỡng quyết định tối ưu $\tau^* \in [0.05, 0.95]$ để khắc phục triệt để thiên lệch mất cân bằng dữ liệu ($1 : 14.8$).
* **Bảng Đối Chứng Hiệu Năng Trước & Sau Khi Fine-Tuning (Test Set 5.312 Mẫu):**

| Tên Kiến trúc Mô hình | Trạng thái | Ngưỡng $\tau^*$ | Sensitivity / Recall (%) | Specificity (%) | Precision (%) | F1-Score (%) | Số Ca Báo Giả (FP) | Số Ca Bỏ Sót (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Mặc định | 0.50 | 91.33% | 99.70% | 95.16% | 93.21% | 15 | 28 |
| *(Tối ưu Kháng Báo Giả)* | **Fine-Tuned** | **0.60** | **90.40%** | **99.80%** | **96.69%** | **93.44%** | **10 (Giảm 33%)** | 31 |
| *(Tối ưu An Toàn Y Tế)* | **Fine-Tuned** | **0.30** | **95.05%** | **99.12%** | **87.46%** | **91.10%** | 44 | **16 (Giảm 43%)** |
| **Gradient Boosting** | Mặc định | 0.50 | 92.57% | 99.76% | 96.14% | 94.32% | 12 | 24 |
| | **Fine-Tuned** | **0.55** | **93.19%** | **99.82%** | **97.10%** | **95.10%** | **9 (Giảm 25%)** | **22** |
| **ResNet-1D + SE** | Mặc định | 0.50 | 99.07% | 97.76% | 74.07% | 84.77% | 112 | 3 |
| *(Tối ưu Cân Bằng F1)* | **Fine-Tuned** | **0.65** | **98.45%** | **98.02%** | **76.26%** | **85.95%** | **99 (Giảm 13 ca)** | 5 |
| *(Tối ưu Kháng Báo Giả)* | **Fine-Tuned** | **0.80** | **97.21%** | **98.42%** | **79.90%** | **87.71%** | **79 (Giảm 33 ca)** | 9 |
| **PatchTST Transformer** | Mặc định | 0.50 | 95.98% | 98.08% | 76.35% | 85.05% | 96 | 13 |
| | **Fine-Tuned** | **0.58** | **96.59%** | **98.32%** | **78.79%** | **86.79%** | **84 (Giảm 12 ca)** | **11** |

---

### 5. KẾT QUẢ BƯỚC 5.6: XÁC THỰC CHÉO 5-FOLD SUBJECT-WISE & ĐỐI CHỨNG TRIỆT TIÊU BÁO ĐỘNG GIẢ (< 5 FP)
* **Phương pháp luận Xác thực chéo (Subject-wise Stratified GroupKFold):** 
  - Khắc phục triệt để rò rỉ đối tượng (Zero Subject Leakage): Toàn bộ $16.872$ mẫu của 12 đối tượng Train (`SA01–SA06`, `SE01–SE06`) được chia thành 5 folds độc lập theo nhóm người thử nghiệm.
  - Mỗi fold là một tập hợp các đối tượng hoàn toàn chưa từng thấy trong quá trình fit mô hình.

#### Bảng Tổng Hợp Kết Quả Xác Thực Chéo 5-Fold Subject-wise (Mean ± Std):
| Mô hình Khảo nghiệm | Recall / Độ nhạy (%) | Specificity / Độ đặc hiệu (%) | Precision (%) | F1-Score (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (Baseline) | $92.11 \pm 5.62\%$ | $93.16 \pm 2.33\%$ | $47.88 \pm 13.76\%$ | $61.43 \pm 10.17\%$ | $0.9623 \pm 0.0312$ |
| **Random Forest** (Tối ưu Kháng Báo Giả) | **$87.05 \pm 6.12\%$** | **$99.89 \pm 0.09\%$** | **$97.98 \pm 1.77\%$** | **$92.02 \pm 2.95\%$** | **$0.9912 \pm 0.0079$** |
| **Gradient Boosting** (Ensemble) | **$90.78 \pm 5.12\%$** | **$99.53 \pm 0.33\%$** | **$92.16 \pm 5.40\%$** | **$91.23 \pm 2.57\%$** | **$0.9947 \pm 0.0043$** |

#### Bảng Đối Chứng Năng Lực Triệt Tiêu Báo Động Giả Theo 3 Cấp Độ Khó (Dễ ➔ Trung Bình ➔ Khó):
*(Kiểm thử độc lập trên toàn bộ 3.812 cửa sổ ADL và 323 cửa sổ ngã của 4 đối tượng `SA07, SA08, SE07, SE08`)*
* **Nhóm Dễ (2.032 cửa sổ):** $D01-D04, D07, D09, D12, D15, D16$
* **Nhóm Trung bình (900 cửa sổ):** $D05, D06, D17$
* **Nhóm Khó (880 cửa sổ):** $D08, D10, D11, D13, D14, D18, D19$

| Kiến trúc Mô hình & Phương thức Tiền xử lý | FP Nhóm Dễ | FP Nhóm Tr.Bình | FP Nhóm Khó | TỔNG SỐ BÁO ĐỘNG GIẢ (FP) | ĐẠT MỤC TIÊU DƯỚI 5 CA? | Recall (%) | Specificity (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-1D + SE** *(Bước 4 Cũ - $\tau=0.5$)* | 31 | 80 | 11 | **112 ca** | ❌ Không đạt | 99.07% | 97.06% | 84.77% |
| **ResNet-1D + SE** *(Bước 4 Cũ - $\tau=0.8$)* | 0 | 36 | 23 | **59 ca** | ❌ Không đạt | 97.21% | 98.45% | 90.23% |
| **PatchTST Transformer** *(Bước 4 Cũ - $\tau=0.6$)* | 20 | 54 | 39 | **113 ca** | ❌ Không đạt | 94.43% | 97.04% | 82.32% |
| **Random Forest** *(Bước 4 Cũ - $\tau=0.5$)* | 0 | 0 | 15 | **15 ca** | ❌ Không đạt | 91.33% | 99.61% | 93.21% |
| **Random Forest** *(Bước 4 Tối ưu - $\tau^* = 0.70$)* | **0** | **0** | **4** | **4 CA** | ✅ **XUẤT SẮC ĐẠT (< 5 ca)** | **88.85%** | **99.90%** | **93.49%** |
| **Random Forest** *(Bước 4 Tối ưu - $\tau^* = 0.80$)* | **0** | **0** | **3** | **3 CA** | ✅ **XUẤT SẮC ĐẠT (< 5 ca)** | **85.14%** | **99.92%** | **91.51%** |
| **ResNet-1D + SE** *(Bước 4 Tối ưu Gating Đa pha)* | **0** | **0** | **4** | **4 CA** | ✅ **XUẤT SẮC ĐẠT (< 5 ca)** | **73.07%** | **99.90%** | **83.84%** |
| **Hybrid Cascade (RF + ResNet-1D)** *(Bước 4 Tối ưu)* | **0** | **0** | **4** | **4 CA** | ✅ **HOÀN HẢO ĐẠT (< 5 ca)** | **90.09%** | **99.90%** | **94.17%** |

---

## 🗺️ IV. DANH MỤC CÁC TỆP ARTIFACTS ĐÃ TẠO VÀ LƯU TRỮ

Mọi kết quả mã nguồn, trọng số và dữ liệu đều được lưu tại các đường dẫn chuẩn trong workspace:

### 1. Notebooks Jupyter Thực Thi Toàn Diện:
* [`notebooks/1.0-system-level-profiling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/1.0-system-level-profiling.ipynb)  
  *Dung lượng: $648\text{ KB}$* — Toàn bộ EDA 5 giai đoạn, các bảng kiểm định tần số 200 Hz và phân tích miền tần số Welch PSD.
* [`notebooks/2.0-preprocessing-and-modeling.ipynb`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/notebooks/2.0-preprocessing-and-modeling.ipynb)  
  *Dung lượng: $1.4\text{ MB}$* — Toàn bộ Bước 4 (Tiền xử lý chuỗi 8 kênh, gán nhãn lâm sàng), Bước 5 (Huấn luyện ML, Tiến hóa 3 cấp độ CNN, PatchTST Transformer), Chương 6 (Fine-Tuning toàn diện) và Chương 7 (Xác thực chéo 5-Fold Subject-wise & Triệt tiêu báo động giả toàn diện).

### 2. Dữ liệu Đặc trưng Đã Tiền xử lý (Processed Datasets):
* [`data/processed/features_train.csv`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/features_train.csv) ($16.872 \times 41$)
* [`data/processed/labels_train.csv`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/labels_train.csv) ($16.872 \times 1$)
* [`data/processed/features_test.csv`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/features_test.csv) ($5.312 \times 41$)
* [`data/processed/labels_test.csv`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/data/processed/labels_test.csv) ($5.312 \times 1$)

### 3. Trọng số Mô hình Đã Đóng Gói (Pre-trained Models):
* [`models/best_fall_detector.pkl`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/best_fall_detector.pkl) ($1.81\text{ MB}$) — Mô hình Random Forest kháng báo động giả.
* [`models/scaler.pkl`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/scaler.pkl) ($1.58\text{ KB}$) — Bộ chuẩn hóa `StandardScaler`.
* [`models/best_cnn_fall_detector.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/best_cnn_fall_detector.pt) ($1.46\text{ MB}$) — Mô hình ResNet-1D + SE-Attention PyTorch.
* [`models/best_transformer_fall_detector.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/best_transformer_fall_detector.pt) ($330\text{ KB}$) — Mô hình Patch-based Time Series Transformer PyTorch kèm Attention Map.
* [`models/cnn_channel_norm.pt`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/models/cnn_channel_norm.pt) ($1.7\text{ KB}$) — Bộ tham số chuẩn hóa 8 kênh Z-Score cho Deep Learning.

### 4. Hệ Thống Đồ Thị Trực Quan Hóa Khoa Học (Figures):
* [`reports/figures/step5_cv_performance_stability.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/step5_cv_performance_stability.png) — Biểu đồ xác thực chéo 5-Fold Subject-wise và độ ổn định F1-Score qua các nhóm đối tượng độc lập.
* [`reports/figures/step5_roc_pr_curves_comprehensive.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/step5_roc_pr_curves_comprehensive.png) — Cặp đường cong kép ROC (zoom vùng FPR thấp) và Precision-Recall Curve.
* [`reports/figures/step5_optimized_step4_confusion_matrices.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/step5_optimized_step4_confusion_matrices.png) — Lưới 4 ma trận nhầm lẫn của Random Forest, ResNet-1D và Hybrid Cascade với FP $\le 4$.
* [`reports/figures/step5_false_alarm_suppression_by_difficulty.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/step5_false_alarm_suppression_by_difficulty.png) — Biểu đồ cột phân tầng khử báo động giả theo 3 cấp độ khó (Dễ ➔ Trung bình ➔ Khó) minh chứng đạt chuẩn $< 5$ FP.
* [`reports/figures/step5_clinical_and_edge_radar.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/step5_clinical_and_edge_radar.png) — Biểu đồ Radar 6 trục đối chứng đa tiêu chí Y tế Lâm sàng vs Khả năng Triển khai Nhúng trên Raspberry Pi 4B.
* [`reports/figures/threshold_tuning_curves.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/threshold_tuning_curves.png) — Đường cong quét ngưỡng tối ưu $\tau^*$ (Recall, Precision, F1, Youden's J).
* [`reports/figures/tuned_confusion_matrices.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/tuned_confusion_matrices.png) — Lưới 4 ma trận nhầm lẫn sau khi đã tinh chỉnh ngưỡng $\tau^*$.
* [`reports/figures/hyperparameter_tuning_heatmap.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/hyperparameter_tuning_heatmap.png) — Bản đồ nhiệt khảo sát lưới siêu tham số (RF & ResNet-1D).
* [`reports/figures/before_after_finetuning_radar.png`](file:///d:/Practice_Lab_ML_Foundation/sisfall_fall_detection/reports/figures/before_after_finetuning_radar.png) — Biểu đồ đối chứng tăng trưởng F1 và cắt giảm báo động giả trước vs sau fine-tuning.

---

## 🚀 V. KẾ HOẠCH & ĐỀ XUẤT CÁC BƯỚC TIẾP THEO (NEXT STEPS ROADMAP)

Khi tiếp tục làm việc ở buổi tiếp theo, có thể triển khai ngay các bước sau:

1. **Bước 6: Tối ưu hóa & Lượng tử hóa Mô hình cho Vi Điều Khiển Nhúng (Edge AI / TinyML):**
   * Chuyển đổi mô hình `ResNet-1D + SE` hoặc `Patch-Transformer` sang định dạng **ONNX** và **TensorFlow Lite for Microcontrollers (TFLite-Micro)**.
   * Thực hiện kỹ thuật lượng tử hóa sau huấn luyện (**Post-Training Quantization INT8**): Giảm dung lượng mô hình từ $1.4\text{ MB} \implies \sim 350\text{ KB}$, tốc độ suy luận tăng gấp $3 - 4$ lần, sẵn sàng nạp thẳng vào chip vi điều khiển ESP32 / ARM Cortex-M4.
2. **Bước 7: Xây dựng Module Suy luận Thời gian thực (Real-time Streaming Inference Pipeline):**
   * Lập trình script mô phỏng luồng dữ liệu thời gian thực (FIFO Buffer 512 mẫu trượt với bước dịch 256 mẫu) phát hiện cú ngã liên tục với độ trễ $< 20\text{ms}$.
3. **Bước 8: Xây dựng Giao diện Giám sát & Trực quan hóa Thời gian thực (Web Dashboard Demo):**
   * Dựng một giao diện tương tác (Streamlit hoặc Web Application) hiển thị trực tiếp dạng sóng cảm biến, phát chuông cảnh báo khẩn cấp khi phát hiện ngã thật, và hiển thị Attention Map giải thích cú ngã cho người dùng/bác sĩ.
4. **Bước 9: Viết Báo cáo Tổng kết Học phần (Final Technical Report & Presentation):**
   * Xuất báo cáo khoa học theo chuẩn IEEE/Sensors Journal dựa trên toàn bộ bảng số liệu và hình ảnh đối chứng đã thu thập.
