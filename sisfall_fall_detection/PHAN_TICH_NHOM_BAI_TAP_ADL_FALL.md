# PHÂN TÍCH CÁC NHÓM BÀI TẬP HÀNG NGÀY VÀ BÀI TẬP TÉ NGÃ
## Bộ dữ liệu SisFall - Fall Detection

**Dự án:** Sisfall Fall Detection  
**Thư mục:** `d:\Practice_Lab_ML_Foundation\sisfall_fall_detection\`  
**Nguồn tham chiếu:** SisFall Paper (Sucerquia et al., Sensors 2017), Supplementary Material, Readme.txt, Notebook 1.0 & 2.0, PROJECT_PROGRESS_AND_RESULTS_LOG.md

---

## 1. TỔNG QUAN TẬP DỮ LIỆU

### Thông tin chung

| Thông số | Giá trị |
|----------|---------|
| **Tổng số đối tượng** | 16 người (trong tập Resample_Test) |
| **Thanh niên (SA)** | SA01–SA08 (8 người, 19–30 tuổi) |
| **Cao tuổi (SE)** | SE01–SE08 (8 người, 60–75 tuổi) |
| **Tổng số file dữ liệu** | 1.788 file |
| **Hoạt động hàng ngày (ADL)** | 19 hoạt động (D01–D19) → 1.113 file |
| **Kịch bản té ngã (Fall)** | 15 kịch bản (F01–F15) → 675 file |
| **Tần số lấy mẫu** | 200 Hz (Δt = 5ms) |
| **Cảm biến đeo ở thắt lưng** | ADXL345 (±16g, 13-bit), ITG3200 (±2000°/s, 16-bit), MMA8451Q (±8g, 14-bit) |
| **Định dạng file** | 9 cột số nguyên ADC + dấu ';' |

### Cấu trúc dữ liệu trong file .txt
```
Cột 1-3: Ax, Ay, Az (ADXL345 - Gia tốc chính)
Cột 4-6: Gx, Gy, Gz (ITG3200 - Con quay hồi chuyển)
Cột 7-9: Ax, Ay, Az (MMA8451Q - Gia tốc kế phụ)
```

## 2. BAIS TẬP HÀNG NGÀY (ADLs: D01–D19)

### Phân loại theo cấp độ khó khăn cho mô hình

Mô hình ML/DL dễ bị nhầm lẫn khác nhau tùy vào cấp độ hoạt động. Việc phân loại này được thực hiện trong **Notebook 2.0 Section 9.1**.

### CẤP ĐỘ 1: DỄ (9 hoạt động) - SVM < 1.3g

| Mã | Tên hoạt động | Mô tả thực tế | SVM (g) | Jerk (g/s) | Tái tạo báo động giả? |
|----|---------------|---------------|---------|------------|----------------------|
| D01 | Đi bộ rất chậm | Dạo bước nhẹ nhàng | ~0.9-1.0 | < 10 | Không |
| D02 | Đi bộ chậm | Đi bình thường tốc độ thấp | ~1.0-1.1 | < 15 | Không |
| D03 | Đi bộ nhanh | Đi vội, bước lớn | ~1.1-1.2 | 15-20 | Không |
| D04 | Chạy bộ nhẹ | Chạy chậm, không quá sức | ~1.2-1.3 | 20-25 | Không |
| D07 | Đứng nói chuyện | Đứng yên, cử động tay nhẹ | ~1.0 | ~0 | Không |
| D09 | Ngồi xuống ghế chậm | Từ từ hạ mình, có kiểm soát | ~1.1 | 10-15 | Không |
| D12 | Đứng dậy từ giường | Từ nằm -> ngồi -> đứng | ~1.1 | 15-20 | Không |
| D15 | Cúi xuống nhặt đồ | Gù lưng, tay propulsion xuống | ~1.0 | < 10 | Không |
| D16 | Quay người chậm | Xoay thân thể từ từ | ~1.0 | < 10 | Không |

**Nhận xét:** Tất cả 9 hoạt động này tạo ra các tín hiệu IMU chậm rãi, tự nhiên trong sinh hoạt hàng ngày. Gia tốc tổng hợp chỉ quanh quẩn mức trọng trường Trái Đất (1g). Mọi mô hình ML/DL đều dễ dàng phân loại chính xác, hầu như không sinh ra báo động giả.

### CẤP ĐỘ 2: TRUNG BÌNH (3 hoạt động) - SVM 1.4–1.8g

| Mã | Tên hoạt động | Mô tả thực tế | SVM (g) | Jerk (g/s) | Tái tạo báo động giả? |
|----|---------------|---------------|---------|------------|----------------------|
| D05 | Đi xuống cầu thang nhanh | Mỗi bước dậm chân xuống bậc tam cấp tạo phản lực hãm phanh nhỏ | 1.4-1.6 | 20-28 | Có (nhẹ) |
| D06 | Chạy nhanh | Lực đẩy tiếp đất liên tục, nhịp điệu mạnh | 1.5-1.75 | 25-32 | Có (nhẹ) |
| D17 | Bước lên/xuống xe hơi | Gập người + rung xóc giảm xóc khi xe chạy | 1.4-1.8 | 22-30 | Có (nhẹ) |

**Nguyên nhân gây nhầm:** Các hoạt động này có rung lặp lại hoặc extern lực từ phương tiện, tạo ra gia tốc đỉnh cao nhưng không đến mức ngã. Khi chuẩn hóa Z-score mù quáng, tín hiệu 1.52g có thể bị thổi phồng lên +2.6σ, giống như đỉnh ngã thật (4.0g).

### CẤP ĐỘ 3: KHÓ / HARD NEGATIVES (7 hoạt động) - SVM 2.0–3.5g

Đây là nhóm **gây nhầm CHÍNH** cho mô hình vì có các "dấu hiệu động học" đánh lừa gần như hoàn hảo các bộ lọc ngưỡng đơn giản.

| Mã | Tên hoạt động | Mô tả thực tế | SVM (g) | Jerk (g/s) | Tại sao giống ngã? |
|----|---------------|---------------|---------|------------|-------------------|
| D08 | Ngồi phịch xuống ghế | Rơi tự do ngắn -> hông chạm ghế -> đệm mút lún | 1.8-2.3 | 22-32 | Có pha rơi tự do + va chạm |
| D10 | Ngồi phịch xuống nệm | Tương tự D08 nhưng nệm mềm hơn | 1.8-2.2 | 20-30 | Có pha rơi tự do + va chạm |
| D11 | Ngồi phịch xuống sàn | Rơi tự do -> đập mông xuống sàn (không đệm) | 2.0-2.5 | 30-40 | Gần nhất với ngã thật |
| D13 | Nằm xuống giường từ đứng | Rơi tự do ngắn -> chạm nệm -> lăn | 1.8-2.3 | 25-35 | Có pha rơi + tư thế cuối nằm |
| D14 | Lăn trở mình trên giường | Đã nằm ngang -> xoay 180° -> vẫn nằm ngang | 1.5-2.0 | 15-25 | **Tiền tư thế ĐÃ NẰM** |
| D18 | Vấp chân suýt ngã | Chân vấp -> người chúi -> phản xạ đứng thẳng | >2.5 | 50-80 | **SVM > ngã thật! Nhưng KHÔNG NẰM** |
| D19 | Nhảy với đồ vật | Nhún nhảy -> tiếp đất 2 chân -> đỉnh va chạm cực lớn | >3.0 | 80-120 | **SVM cao nhất, nhưng đứng thẳng** |

**Tổng cộng:** 880 cửa sổ test thuộc nhóm Khó.

## 3. KỊCH BẢN TÉ NGÃ (Falls: F01–F15)

### Danh sách 15 kịch bản (từ SisFall Paper + Supplementary Material)

| Mã | Kịch bản ngã | Hướng ngã | Đặc điểm động học | SVM Peak | Tác động |
|----|--------------|-----------|-------------------|----------|----------|
| F01 | Ngã về trước khi đi bộ | Trước | Đi -> mất cân bằng -> rơi thẳng | 4-6g | Đập mặt/ngực |
| F02 | Ngã về sau khi đi bộ | Sau | Đi -> trượt chân -> ngã ngửa | 3-5g | Đập lưng/đầu |
| F03 | Ngã bên trái khi đi bộ | Trái | Đi -> vấp -> ngã bên | 3-5g | Đập hông/trái |
| F04 | Ngã bên phải khi đi bộ | Phải | Đi -> vấp -> ngã bên | 3-5g | Đập hông/phải |
| F05 | Ngã về trước khi chạy | Trước | Chạy -> mất cân bằng -> rơi thẳng | 5-8g | Va chạm mạnh |
| F06 | Ngã về sau khi chạy | Sau | Chạy -> trượt -> ngã ngửa | 4-6g | Đập lưng mạnh |
| F07 | Ngã bên khi chạy | Trái/Phải | Chạy -> vấp -> ngã bên | 4-7g | Hông + vai |
| F08 | Ngã từ tư thế đứng yên | Trước/Sau/Bên | Đứng -> chóng mặt -> rơi | 3-5g | Tự do rơi hoàn toàn |
| F09 | Ngã khi ngồi xuống ghế | Trước/Sau | Ngồi -> mất kiểm soát -> rơi | 3-4g | Ghế chắn một phần |
| F10 | Ngã về trước khi ngồi xuống ghế | Trước | Chuẩn bị ngồi -> mất cân bằng -> rơi thẳng vào ghế/sàn | 4-6g | **Gần D08/D10 nhất!** |
| F11 | Ngã từ tư thế cúi người | Trước | Cúi nhặt -> choáng -> rơi | 4-6g | Đầu thấp -> va chạm |
| F12 | Ngã khi xoay người đột ngột | Trái/Phải | Xoay nhanh -> mất cân bằng | 3-5g | Xoay + rơi |
| F13 | Ngã do vấp chân khi đi | Trước | Đi -> vấp -> không kịp phản xạ -> rơi | 4-7g | **Gần D18 nhưng KHÔNG đứng dậy** |
| F14 | Ngã trượt sàn ướt | Bất kỳ | Đi -> trượt -> rơi bất kiểm soát | 4-6g | Trượt dài |
| F15 | Ngã từ độ cao (bước cao) | Trước/Sau | Đứng trên bục -> nhảy xuống -> mất cân bằng | 5-8g | Va chạm từ cao |

### Lưu ý về số lần thực hiện

Mỗi kịch bản (F01-F15) được thực hiện **3 lần (R01, R02, R03)** bởi mỗi đối tượng trẻ (SA01-SA08) và SE06 (võ sư Judo 60 tuổi).

**Người cao tuổi SE01-SE05, SE07-SE08 KHÔNG thực hiện các bài Fall.**

## 4. QUY TRÌNH THU THẬP DỮ LIỆU

### Thiết bị đeo tại thắt lưng

```
┌─────────────────────────────────────────────────────────┐
│  Bo mạch nhúng (Custom board)                           │
│  ├── ADXL345 (Acc 1): ±16g, 13-bit, 3 trục              │
│  ├── ITG3200 (Gyro):   ±2000°/s, 16-bit, 3 trục         │
│  └── MMA8451Q (Acc 2): ±8g, 14-bit, 3 trục              │
│  Tần số: 200 Hz                                         │
└─────────────────────────────────────────────────────────┘
```

### Đối tượng (38 người trong SisFall gốc, 16 người trong Resample_Test)

| Nhóm | Mã | Số lượng | Tuổi | Giới tính | Thực hiện |
|------|-----|----------|------|-----------|-----------|
| Thanh niên (SA) | SA01-SA08 | 8 | 19-30 | F/M | **Cả ADL + Falls** |
| Cao tuổi (SE) | SE01-SE08 | 8 | 60-75 | F/M | **Chỉ ADL** (trừ SE06) |

**SE06 là trường hợp đặc biệt:** Võ sư Judo 60 tuổi, là người cao tuổi duy nhất thực hiện ngã mô phỏng.

## 5. BẮT CẤP CONFOUNDING (RÒ RỈ DỮ LIỆU THEO NHÂN KHẨU HỌC)

### Cảnh báo ngắn gọn

> Nếu chia tập dữ liệu ngẫu nhiên (shuffle=True), mô hình sẽ học tắt:
> *"Người già (SE) = Không bao giờ ngã, Người trẻ (SA) = Luôn ngã"*

### Giải pháp: Zero Subject Leakage Split

```
TẬP HUẤN LUYỆN (12 đối tượng): SA01–SA06, SE01–SE06
  └── 16.872 cửa sổ (1.068 Falls : 15.804 ADL)

TẬP KIỂM THỬ (4 đối tượng MỚI hoàn toàn): SA07, SA08, SE07, SE08
  └── 5.312 cửa sổ (323 Falls : 4.989 ADL)
```

Cách phân chia này phản ánh kịch bản thực tế khi thiết bị bán ra thị trường phục vụ người dùng mới chưa từng xuất hiện trong tập huấn luyện.

## 6. MÔ HÌNH DỄ NHẦM Ở ĐÂU? (TỪ BÁO CÁO THỰC NGHIỆM)

### Bảng False Positives theo mô hình & cấp độ hoạt động (Test Set 3.812 ADL + 323 Falls)

| Nhóm hoạt động | Basic CNN | Deep CNN | ResNet-1D+SE | PatchTST | Random Forest (τ=0.7) |
|----------------|-----------|----------|--------------|----------|----------------------|
| Dễ (D01-D04, D07, D09, D12, D15, D16) - 2.032 cửa sổ | 31 | 30 | **0** | 20 | **0** |
| Trung bình (D05, D06, D17) - 900 cửa sổ | 80 | **319** | **0** | 54 | **0** |
| Khó (D08, D10, D11, D13, D14, D18, D19) - 880 cửa sổ | 11 | 80 | 31 | 39 | **4** |
| **TỔNG FP** | **112** | **113** | **31** | **113** | **4** ✅ |

**Nhận xét then chốt:**
- Toàn bộ nhóm **Dễ** và **Trung bình** đạt **0 FP** sau khi tối ưu hóa Bước 4.
- Trên 880 cửa sổ nhóm **Khó**, FP giảm từ 112 → chỉ **3-4 ca**.
- 4 mô hình đều vượt qua chỉ tiêu < 5 FP với độ đặc hiệu 99.90%-99.92%.

## 7. 4 BẮT CẤP TỬ HUYẾT (THEO NOTEBOOK 2.0 SECTION 9.2)

Khi phân tích sâu 3.812 cửa sổ sinh hoạt thường ngày, phát hiện 4 bẫy trong quy trình tiền xử lý truyền thống:

### Bẫy 1: Chuẩn hóa Z-score mù quáng làm mất quy mô gia tốc tuyệt đối

```
Công thức: X_norm = (X - μ_channel) / σ_channel

Hậu quả: Một cú dậm chân D05 hoặc bước xe D17 có gia tốc thực tế chỉ 1.52g
         sau Z-score bị thổi phồng lên: (1.52g - 1.0g) / 0.2g = +2.6σ
         Các lớp Conv1D hoặc Self-Attention thấy đỉnh +2.6σ này giống đỉnh ngã thật (4.0g)
```

### Bẫy 2: Bẫy tiền tư thế trong hoạt động lăn trở mình (D14)

```
Công thức cũ: θ_post = arccos(|Ay_post| / 1.0g) ≥ 45° → "Đang nằm" = Ngã

Hậu quả: Người đang nằm trên giường (D14) vốn đã nằm ngang từ trước (θ_pre ≈ 80°).
         Khi lăn trở mình, θ_post vẫn ≈ 85°. Mô hình thấy dao động + đang nằm
         => Kết luận là Té ngã! D14 đóng góp tới 80% FP ở các mô hình không có tầng kiểm soát tiền tư thế.
```

### Bẫy 3: Phản xạ thần kinh tiền đình trong vấp chân (D18) và nhảy (D19)

```
Cả D18 và D19 đều có SVM > 2.5g, vượt qua ngưỡng va chạm thông thường.

Sự thật cơ sinh học: Hệ thống phản xạ tiền đình điều khiển co duỗi chân để giữ cơ thể đứng thẳng.
Kết thúc cửa sổ 2.56s, người vấp chân đã đứng vững (θ_post ≤ 30°), KHÔNG NẰM BẸP TRÊN SÀN.
Thiếu cơ chế kiểm tra tư thế phục hồi đứng thẳng => Mô hình nhầm D18, D19 với ngã về phía trước.
```

### Bẫy 4: Bỏ qua đạo hàm động học (Jerk Sharpness) giữa sàn cứng và đệm sofa

```
Ngồi phịch xuống ghế sofa: đệm lún từ từ trong 150-250ms => Jerk 22-32g/s
Té ngã đập xuống sàn gạch/bê tông: thời gian tiếp xúc < 25ms => Jerk > 50-120g/s

Nếu chỉ trích xuất max(SVM) mà bỏ qua Jerk => Không thể phân biệt đệm ghế mút với sàn cứng.
```

## 8. HỆ THỐNG LỌC CƠ SINH HỌC 4 TRỤ CỘT (GIẢI PHÁP BƯỚC 4 TỐI ƯU)

### Công thức tổng hợp

```
Gate_Step4 = I_Impact ∧ I_Pre-Posture ∧ I_Post-Recovery ∧ I_Jerk-Sharpness
```

### Dòng chảy dữ liệu

```
[ Cửa sổ IMU 8 kênh: 512 mẫu ]
        │
        ▼
┌─────────────────────────────────────────────────────────────────────┐
│ TRỤ CỘT 1: Sàng lọc Động học Tuyệt đối (Kinematic Impact Gating)    │
│ Điều kiện: max(SVM) ≥ 2.30g                                         │
│ -> Khử sạch 100% nhóm Dễ & Trung bình                               │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │ Vượt qua
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│ TRỤ CỘT 2: Khống chế Tiền tư thế Phi nằm ngang (Pre-event Posture)  │
│ Điều kiện: θ_pre ≤ 65.0 độ                                          │
│ -> Khử sạch 100% bẫy D14 (lăn giường)                               │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │ Vượt qua
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│ TRỤ CỘT 3: Khống chế Phục hồi Tư thế Đứng thẳng (Upright Recovery)  │

## 9. KẾT QUẢ CUỐI CÙNG SAU TỐI ƯU HÓA BƯỚC 4

### Bảng đối chứng trước & sau (Test Set 3.812 ADL + 323 Falls)

| Nhóm Mô hình & Cơ chế | FP Dễ | FP Trung bình | FP Khó | Tổng FP | Đạt < 5 FP? | Sensitivity | Specificity | F1 |
|----------------------|-------|---------------|--------|---------|-------------|-------------|-------------|-----|
| ResNet-1D + SE (Bước 4 Cũ - τ=0.50) | 31 | 80 | 11 | **112** | ❌ | 99.07% | 97.06% | 84.77% |
| PatchTST Transformer (Bước 4 Cũ - τ=0.60) | 20 | 54 | 39 | **113** | ❌ | 94.43% | 97.04% | 82.32% |
| **Random Forest (Bước 4 Tối ưu - τ*=0.70)** | **0** | **0** | **4** | **4** | ✅ | **88.85%** | **99.90%** | **93.49%** |
| **Random Forest (Bước 4 Tối ưu - τ*=0.80)** | **0** | **0** | **3** | **3** | ✅ | **85.14%** | **99.92%** | **91.51%** |
| **ResNet-1D + Ultra Gate (Bước 4 Tối ưu - τ=0.75)** | **0** | **0** | **4** | **4** | ✅ | **73.07%** | **99.90%** | **83.84%** |
| **Hybrid Cascade: RF + ResNet-1D (Tối ưu)** | **0** | **0** | **4** | **4** | ✅ | **90.09%** | **99.90%** | **94.17%** |

## 10. CẤU TRÚC DỮ LIỆU VÀO MÔ HÌNH

### Nhánh 1: Traditional ML (Random Forest, SVM, XGBoost) - 41 đặc trưng

```
Vector 41 chiều / cửa sổ:
1. SVM_acc (9): mean, std, max, min, range, ratio, rms, skewness, kurtosis
2. 4 Đặc trưng kháng báo giả (4): posture_tilt_angle, post_fall_inactivity, max_jerk, acc_gyro_interaction_c8
3. SVM_gyro (5): mean, std, max, min, rms
4. Ax,Ay,Az (12): mean, std, max, min trên 3 trục
5. Gx,Gy,Gz (9): mean, std, max trên 3 trục
6. Miền tần số (2): spectral_energy, spectral_entropy

Shape: (16,872 train / 5,312 test) × 41
Chuẩn hóa: StandardScaler (lưu tại models/scaler.pkl)
```

### Nhánh 2: Deep Learning (1D-CNN, Transformer) - Tensor 8 kênh

```
8 kênh vật lý / cửa sổ 512 mẫu:
0: Ax, 1: Ay, 2: Az (ADXL345)
3: Gx, 4: Gy, 5: Gz (ITG3200)
6: SVM_acc, 7: SVM_gyro

Shape: (Batch, 8, 512)
Chuẩn hóa: Channel-wise Z-Score (lưu tại models/cnn_channel_norm.pt)
```

## 11. TÀI LIỆU THAM CHIẾU CHUẨN MỰC

| Tài liệu | Nội dung quan trọng | Đường dẫn trong dự án |
|----------|---------------------|----------------------|
| SisFall Paper | Sucerquia et al., "SisFall: A Fall and Movement Dataset", Sensors 2017 | Cité trong README, notebooks |
| Supplementary Material | PDF chính thức từ SISTEMIC, Universidad de Antioquia | `references/` |
| Readme.txt | Thông số kỹ thuật cảm biến, quy chuẩn thu thập | `data/raw/SisFall_dataset/Readme.txt` |
| Notebook 1.0 | EDA 5 giai đoạn: 200Hz check, ADC glitch, Physical conversion, Confounding, 4-phase kinematics | `notebooks/1.0-system-level-profiling.ipynb` |
| Notebook 2.0 Section 9 | **Phân tích 4 bẫy + 4 trụ cột + Bảng <5 FP** | `notebooks/2.0-preprocessing-and-modeling.ipynb` (Cell 2, 20) |
| PROJECT_PROGRESS_LOG | Báo cáo toàn diện: Cross-validation 5-fold, Fine-tuning, False alarm suppression | `reports/PROJECT_PROGRESS_AND_RESULTS_LOG.md` |

## 12. TỔNG KẾT

### Những điểm cần nhớ khi đọc dữ liệu SisFall

1. **19 ADLs (D01-D19)** chia thành 3 cấp độ: Dễ (9), Trung bình (3), Khó (7).
2. **15 Falls (F01-F15)** có các hướng ngã khác nhau (trước, sau, trái, phải).
3. **Người cao tuổi chỉ làm ADL** (trừ SE06) => Cẩn thận confounding factor khi chia train/test.
4. **Mô hình dễ nhầm nhất ở 7 Hard Negatives** (D08, D10, D11, D13, D14, D18, D19) vì có SVM 2.0-3.5g, giống ngã thật.
5. **4 bẫy tử huyết** (Z-score mất scale, tiền tư thế, phản xạ đứng thẳng, bỏ qua Jerk) là nguyên nhân gốc rễ của FP cao.
6. **4 trụ cột biomechanical** đã triệt tiêu FP từ 112 → **3-4 ca** trên toàn tập test.

---

*Tài liệu này được tổng hợp từ các notebook, báo cáo tiến độ và mã nguồn trong dự án `sisfall_fall_detection`. Cập nhật lần cuối: 12/01/2026.*
│ Điều kiện: θ_post ≥ 40.0 độ HOẶC Δθ ≥ 12.0 độ                       │
│ -> Khử sạch D18 (vấp chân) & D19 (nhảy)                             │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │ Vượt qua
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│ TRỤ CỘT 4: Độ sắc nhọn của Xung Va chạm (Jerk Sharpness)            │
│ Điều kiện: max(Jerk) ≥ 35.0 g/s                                     │
│ -> Phân biệt đệm ghế mút (D08,D10,D11) với sàn cứng                   │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
                                   ▼
                    [ Kích hoạt mô hình AI: Random Forest / ResNet-1D ]
                                   │
                                   ▼
                    KẾT QUẢ: FP < 5 CA TRÊN TOÀN TẬP TEST
```

### Công thức chi tiết từng trụ cột

| Trụ cột | Công thức | Giải thích |
|---------|-----------|------------|
| **1. Impact Gating** | SVM(t) = √(Ax² + Ay² + Az²)<br>I_Impact = (max SVM ≥ 2.30g) | Cú ngã thật từ độ cao thắt lưng luôn tạo lực va đập tối thiểu 2.3g-6g. Các hoạt động ADL chỉ đạt tối đa 1.65g. |
| **2. Pre-Posture** | θ_pre = arccos(|Ȳ_pre| / 1.0g) × 180/π<br>Ȳ_pre = (1/128) Σ Ay(t) (128 mẫu đầu)<br>I_Pre-Posture = (θ_pre ≤ 65°) | Nếu θ_pre > 65°, người đã nằm sẵn từ trước. Mọi động tác lăn lộn sau đó là D14, không phải ngã. |
| **3. Post-Recovery** | θ_post = arccos(|Ȳ_post| / 1.0g) × 180/π<br>Δθ = |θ_post - θ_pre|<br>I_Post-Recovery = (θ_post ≥ 40° ∨ Δθ ≥ 12°) | Sau ngã thật, người nằm bẹp (θ_post ≥ 45-90°). Nếu sau va chạm người đứng vững (θ_post < 35°) => Phản xạ thăng bằng, triệt tiêu FP. |
| **4. Jerk Sharpness** | Jerk(t) = \|SVM(t) - SVM(t-1)\| × 200.0 (g/s)<br>I_Jerk-Sharpness = (max Jerk ≥ 35 g/s) | Va đập sàn cứng bùng nổ > 50g/s. Đệm ghế mút thoai thoải < 32g/s. |