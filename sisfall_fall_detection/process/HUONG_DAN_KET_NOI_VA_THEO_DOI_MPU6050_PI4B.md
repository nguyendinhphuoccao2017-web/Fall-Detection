# HƯỚNG DẪN CHI TIẾT: KẾT NỐI, THU THẬP & THEO DÕI DỮ LIỆU MPU6050 TRÊN RASPBERRY PI 4B
> **Tài liệu hướng dẫn thực hành - Dự án Phát hiện té ngã (SisFall Fall Detection)**  
> *Phần cứng: Raspberry Pi 4B + Module IMU 6-DoF MPU6050 (GY-521)*  
> *Ngày tạo: 17/11/2026*

---

## 🎯 MỤC LỤC
1. [Chuẩn bị Phần cứng & Sơ đồ Cắm dây Dupont](#1-chuẩn-bị-phần-cứng--sơ-đồ-cắm-dây-dupont)
2. [Lưu ý Quan trọng khi Hàn Chân MPU6050](#2-lưu-ý-quan-trọng-khi-hàn-chân-mpu6050)
3. [Kích hoạt Cổng I2C & Kiểm tra "Bắt tay" Phần cứng](#3-kích-hoạt-cổng-i2c--kiểm-tra-bắt-tay-phần-cứng)
4. [Cấu hình Thanh ghi Chuẩn Khoa học (Tránh Bẫy Clipping ±2g)](#4-cấu-hình-thanh-ghi-chuẩn-khoa-học-tránh-bẫy-clipping-2g)
5. [Phương pháp 1: Theo dõi Dữ liệu Thời gian thực trên Terminal Console](#5-phương-pháp-1-theo-dõi-dữ-liệu-thời-gian-thực-trên-terminal-console)
6. [Phương pháp 2: Theo dõi Đồ thị Dạng sóng qua Web Dashboard (Khuyên dùng)](#6-phương-pháp-2-theo-dõi-đồ-thị-dạng-sóng-qua-web-dashboard-khuyên-dùng)
7. [Phương pháp 3: Script Thu thập & Ghi dữ liệu Chuẩn Tần số 200 Hz (Dataset Logger)](#7-phương-pháp-3-script-thu-thập--ghi-dữ-liệu-chuẩn-tần-số-200-hz-dataset-logger)
8. [Checklist Xử lý Lỗi Thường gặp (Troubleshooting)](#8-checklist-xử-lý-lỗi-thường-gặp-troubleshooting)

---

## 1. Chuẩn bị Phần cứng & Sơ đồ Cắm dây Dupont

Bạn cần chuẩn bị:
* 1 Bo mạch **Raspberry Pi 4B** đã cài hệ điều hành Raspberry Pi OS.
* 1 Cảm biến **MPU6050 (GY-521)** đã hàn chân.
* **4 sợi dây Dupont Cái - Cái (Female-to-Female)**.

### Bảng Chi tiết 4 Chân Cần Cắm:
| Chân MPU6050 | Cắm vào chân Pi 4B (Physical Pin) | Chức năng trên Pi 4B | Màu dây khuyên dùng | Mục đích |
| :---: | :---: | :---: | :---: | :--- |
| **VCC** | **Pin 1** | **3.3V Power** | 🔴 Đỏ | Cấp nguồn 3.3V (An toàn cho Pi) |
| **GND** | **Pin 6** | **Ground (GND)** | ⚫ Đen | Nối mass đất chung |
| **SCL** | **Pin 5** | **GPIO 3 (SCL)** | 🟡 Vàng | Xung nhịp đồng bộ I2C Clock |
| **SDA** | **Pin 3** | **GPIO 2 (SDA)** | 🟢 Xanh lá | Đường truyền tín hiệu I2C Data |

*Các chân còn lại trên MPU6050 gồm **XDA, XCL, AD0, INT** để trống hoàn toàn (không cắm).*

### Sơ đồ Định vị Chân GPIO trên Raspberry Pi 4B:
Cầm bo mạch Pi 4B sao cho cổng USB/Ethernet quay xuống dưới, 40 chân GPIO nằm góc trên bên phải:

```
                      MÉP TRÊN BO MẠCH PI 4B
          ┌──────────────────────────────────────────────┐
          │   Pin 1  (3.3V) 🔴  ⚫ Pin 2  (5V)           │
          │   Pin 3  (SDA)  🟢  ⚫ Pin 4  (5V)           │
          │   Pin 5  (SCL)  🟡  ⚫ Pin 6  (GND) ⚫       │ <--- CẮM 4 CHÂN NÀY!
          │   Pin 7  (GPIO4)    ⚫ Pin 8  (TXD)          │
          │   ...               ...                      │
          │   Pin 39 (GND)      ⚫ Pin 40 (GPIO21)       │
          └──────────────────────────────────────────────┘
              (Hàng lẻ: Nằm bên trong)   (Hàng chẵn: Nằm sát mép ngoài)
```

---

## 2. Lưu ý Quan trọng khi Hàn Chân MPU6050

Khi mang cảm biến đi hàn:
1. **Ưu tiên hàn hàng chân vuông (uốn cong $90^\circ$):** Chân uốn cong giúp dây cắm ép sát bề mặt bảng mạch, rất thuận tiện khi ốp vào đai thắt lưng, không bị cấn hay gãy chân khi vận động.
2. **Không ngâm mỏ hàn quá nhiệt:** MPU6050 là vi cơ điện tử silicon (MEMS). Mỗi mối hàn chỉ tiếp xúc $2 - 3$ giây để tránh hỏng cảm biến.
3. **Đo kiểm tra chập chân:** Đảm bảo không bị lem thiếc gây chập giữa chân **VCC và GND** hoặc **SDA và SCL**.

---

## 3. Kích hoạt Cổng I2C & Kiểm tra "Bắt tay" Phần cứng

Mở Terminal trên Pi 4B (trực tiếp hoặc qua SSH từ máy tính), thực hiện lần lượt:

### Bước 3.1: Kích hoạt giao tiếp I2C
```bash
sudo raspi-config
```
* Chọn `3 Interface Options` $\to$ `I4 I2C` $\to$ Chọn `Yes` $\to$ Chọn `Finish`.

### Bước 3.2: Cài đặt công cụ I2C và thư viện Python
```bash
sudo apt update
sudo apt install -y i2c-tools python3-smbus2 python3-pip
pip3 install flask
```

### Bước 3.3: Quét kiểm tra kết nối phần cứng
```bash
i2cdetect -y 1
```
* **Kết quả chuẩn xác 100%:** Bảng ma trận xuất hiện số **`68`** tại hàng `60`, cột `8`:
```text
     0  1  2  3  4  5  6  7  8  9  a  b  c  d  e  f
00:          -- -- -- -- -- -- -- -- -- -- -- -- -- 
...
60: -- -- -- -- -- -- -- -- 68 -- -- -- -- -- -- -- 
```
*(Nếu thấy hiện `68`, phần cứng đã sẵn sàng truyền nhận dữ liệu).*

---

## 4. Cấu hình Thanh ghi Chuẩn Khoa học (Tránh Bẫy Clipping ±2g)

> [!CAUTION]
> ### ⚠️ TỬ HUYỆT BÃO HÒA GIA TỐC:
> Thư viện mẫu trên mạng mặc định đặt dải gia tốc là **$\pm 2g$**. Khi ngã, lực va chạm đạt $3g - 6g$, cảm biến sẽ bị bão hòa (clipping phẳng đỉnh), mất hoàn toàn thông tin cú ngã!

### Quy chuẩn thiết lập bắt buộc trong code:
* **Gia tốc (Accelerometer):** Đặt dải **$\pm 16g$** $\implies$ Thanh ghi `0x1C = 0x18`.  
  Hệ số quy đổi: $\text{Scale} = 2048.0\text{ LSB}/g \implies A (g) = \frac{\text{Raw}}{2048.0}$.
* **Vận tốc góc (Gyroscope):** Đặt dải **$\pm 2000^\circ/\text{s}$** $\implies$ Thanh ghi `0x1B = 0x18`.  
  Hệ số quy đổi: $\text{Scale} = 16.4\text{ LSB}/(^\circ/\text{s}) \implies G (^\circ/\text{s}) = \frac{\text{Raw}}{16.4}$.
* **Thoát Sleep mode:** Ghi `0x01` vào thanh ghi `PWR_MGMT_1 (0x6B)`.

---

## 5. Phương pháp 1: Theo dõi Dữ liệu Thời gian thực trên Terminal Console

Cách này nhanh nhất, xem trực tiếp qua SSH từ máy tính, có thanh đồ họa tổng lực $SVM$ tự động co giãn.

Tạo tệp:
```bash
nano monitor_terminal.py
```
Dán nội dung code sau:

```python
import smbus2
import time
import math
import struct

ADDR = 0x68
bus = smbus2.SMBus(1)

# Khởi tạo MPU6050
bus.write_byte_data(ADDR, 0x6B, 0x01) # Đánh thức cảm biến
bus.write_byte_data(ADDR, 0x1C, 0x18) # Accel: +-16g (2048 LSB/g)
bus.write_byte_data(ADDR, 0x1B, 0x18) # Gyro: +-2000 deg/s (16.4 LSB/deg/s)

time.sleep(0.1)
print("\033[2J") # Xóa trắng màn hình

try:
    while True:
        # Đọc 14 bytes liên tục từ 0x3B
        data = bus.read_i2c_block_data(ADDR, 0x3B, 14)
        raw = struct.unpack(">hhhhhhh", bytes(data))
        
        ax = raw[0] / 2048.0
        ay = raw[1] / 2048.0
        az = raw[2] / 2048.0
        gx = raw[4] / 16.4
        gy = raw[5] / 16.4
        gz = raw[6] / 16.4
        
        # Độ lớn tổng vector gia tốc
        svm = math.sqrt(ax**2 + ay**2 + az**2)
        
        bar_len = int(min(svm * 10, 40))
        bar = "█" * bar_len + "░" * (40 - bar_len)
        
        # In cố định tại đầu màn hình
        print("\033[H", end="")
        print("=" * 65)
        print(" 🛰️  GIÁM SÁT DỮ LIỆU CẢM BIẾN MPU6050 TRÊN RASPBERRY PI 4B")
        print("=" * 65)
        print(f" [GIA TỐC (g)]    Ax: {ax:+6.2f} g  |  Ay: {ay:+6.2f} g  |  Az: {az:+6.2f} g")
        print(f" [VẬN TỐC GÓC]    Gx: {gx:+6.1f}°/s |  Gy: {gy:+6.1f}°/s |  Gz: {gz:+6.1f}°/s")
        print("-" * 65)
        print(f" [TỔNG LỰC SVM]   {svm:5.2f} g  [{bar}]")
        
        if svm > 2.3:
            print(" 🚨 CẢNH BÁO: XUNG VA CHẠM MẠNH (NGUY CƠ TÉ NGÃ)!            ")
        else:
            print(" 🟢 TRẠNG THÁI: HOẠT ĐỘNG BÌNH THƯỜNG                          ")
        print("=" * 65)
        print(" Nhấn Ctrl + C để dừng chương trình.")
        
        time.sleep(0.05) # Làm mới 20 lần/giây
except KeyboardInterrupt:
    print("\nĐã dừng giám sát an toàn!")
```

Chạy chương trình:
```bash
python3 monitor_terminal.py
```

---

## 6. Phương pháp 2: Theo dõi Đồ thị Dạng sóng qua Web Dashboard (Khuyên dùng)

Người thử nghiệm sẽ đeo Pi trên thắt lưng đi lại. Phương pháp tốt nhất là mở trình duyệt trên laptop/điện thoại xem sóng trực tiếp qua mạng WiFi.

Tạo tệp:
```bash
nano web_monitor.py
```
Dán nội dung code sau:

```python
from flask import Flask, jsonify, render_template_string
import smbus2, struct, math, time

app = Flask(__name__)
ADDR = 0x68
bus = smbus2.SMBus(1)

# Khởi tạo MPU6050
bus.write_byte_data(ADDR, 0x6B, 0x01)
bus.write_byte_data(ADDR, 0x1C, 0x18) # +-16g
bus.write_byte_data(ADDR, 0x1B, 0x18) # +-2000 deg/s

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Live MPU6050 Monitor</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; text-align: center; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
        .card { max-width: 900px; margin: auto; background: #1e293b; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3); }
        .chart-box { position: relative; height: 380px; width: 100%; }
        .stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 20px; }
        .stat-item { background: #334155; padding: 10px; border-radius: 8px; }
        .stat-val { font-size: 20px; font-weight: bold; }
    </style>
</head>
<body>
    <div class="card">
        <h2>🛰️ GIÁM SÁT DẠNG SÓNG GIA TỐC THỜI GIAN THỰC (PI 4B + MPU6050)</h2>
        <div class="stat-grid">
            <div class="stat-item">Ax: <span id="vAx" class="stat-val" style="color:#ef4444">0.0</span> g</div>
            <div class="stat-item">Ay: <span id="vAy" class="stat-val" style="color:#38bdf8">0.0</span> g</div>
            <div class="stat-item">Az: <span id="vAz" class="stat-val" style="color:#4ade80">0.0</span> g</div>
            <div class="stat-item">SVM: <span id="vSvm" class="stat-val" style="color:#facc15">1.0</span> g</div>
        </div>
        <div class="chart-box">
            <canvas id="liveChart"></canvas>
        </div>
    </div>

    <script>
        const ctx = document.getElementById('liveChart').getContext('2d');
        const MAX_PTS = 60;
        const chart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: Array(MAX_PTS).fill(''),
                datasets: [
                    { label: 'Ax (Ngang hông)', borderColor: '#ef4444', borderWidth: 1.5, data: Array(MAX_PTS).fill(0), fill: false },
                    { label: 'Ay (Dọc sống lưng)', borderColor: '#38bdf8', borderWidth: 1.5, data: Array(MAX_PTS).fill(0), fill: false },
                    { label: 'Az (Trước bụng)', borderColor: '#4ade80', borderWidth: 1.5, data: Array(MAX_PTS).fill(0), fill: false },
                    { label: 'SVM (Tổng hợp)', borderColor: '#facc15', borderWidth: 2.5, data: Array(MAX_PTS).fill(1), fill: false }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                scales: {
                    y: { min: -3.0, max: 4.0, grid: { color: '#475569' } },
                    x: { display: false }
                }
            }
        });

        setInterval(() => {
            fetch('/data').then(r => r.json()).then(d => {
                document.getElementById('vAx').innerText = d.ax;
                document.getElementById('vAy').innerText = d.ay;
                document.getElementById('vAz').innerText = d.az;
                document.getElementById('vSvm').innerText = d.svm;

                chart.data.datasets[0].data.shift(); chart.data.datasets[0].data.push(d.ax);
                chart.data.datasets[1].data.shift(); chart.data.datasets[1].data.push(d.ay);
                chart.data.datasets[2].data.shift(); chart.data.datasets[2].data.push(d.az);
                chart.data.datasets[3].data.shift(); chart.data.datasets[3].data.push(d.svm);
                chart.update();
            });
        }, 50); // Cập nhật 20 FPS (50ms)
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/data')
def get_data():
    data = bus.read_i2c_block_data(ADDR, 0x3B, 14)
    raw = struct.unpack(">hhhhhhh", bytes(data))
    ax = round(raw[0] / 2048.0, 2)
    ay = round(raw[1] / 2048.0, 2)
    az = round(raw[2] / 2048.0, 2)
    svm = round(math.sqrt(ax**2 + ay**2 + az**2), 2)
    return jsonify({'ax': ax, 'ay': ay, 'az': az, 'svm': svm})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
```

Chạy server:
```bash
python3 web_monitor.py
```
Mở trình duyệt trên máy tính/điện thoại, truy cập:
`http://<IP_CỦA_PI>:5000` *(hoặc `http://raspberrypi.local:5000`)*.

---

## 7. Phương pháp 3: Script Thu thập & Ghi dữ liệu Chuẩn Tần số 200 Hz (Dataset Logger)

Khi bắt đầu thu thập bài bản theo từng kịch bản thử nghiệm ($D01 - D19$, $F01 - F15$), dùng script này để ghi tệp text đúng chuẩn của SisFall:

Tạo tệp:
```bash
nano record_trial.py
```
Dán nội dung code sau:

```python
import time
import struct
import math
from pathlib import Path
import smbus2

ADDR = 0x68
bus = smbus2.SMBus(1)

def init_mpu():
    bus.write_byte_data(ADDR, 0x6B, 0x01)
    bus.write_byte_data(ADDR, 0x1A, 0x03) # DLPF 44Hz chống răng cưa
    bus.write_byte_data(ADDR, 0x19, 0x04) # 1kHz / (1+4) = 200Hz
    bus.write_byte_data(ADDR, 0x1C, 0x18) # +-16g
    bus.write_byte_data(ADDR, 0x1B, 0x18) # +-2000 deg/s

def record_activity(activity_code, subject_id, trial_no, duration_sec=12.0, save_dir="data_real"):
    path = Path(save_dir) / subject_id
    path.mkdir(parents=True, exist_ok=True)
    file_path = path / f"{activity_code}_{subject_id}_R{trial_no:02d}.txt"

    total_samples = int(duration_sec * 200) # 200 Hz
    records = []

    print(f"\n=======================================================")
    print(f"CHUẨN BỊ ĐO: {activity_code} | ĐỐI TƯỢNG: {subject_id} | LẦN: {trial_no}")
    print(f"Thời lượng: {duration_sec}s ({total_samples} mẫu)")
    print("3... 2... 1... BẮT ĐẦU THỰC HIỆN ĐỘNG TÁC!")
    print("=======================================================")

    dt = 1.0 / 200.0 # 5ms
    t_start = time.perf_counter()
    next_t = t_start

    for _ in range(total_samples):
        data = bus.read_i2c_block_data(ADDR, 0x3B, 14)
        raw = struct.unpack(">hhhhhhh", bytes(data))
        # raw: [ax, ay, az, temp, gx, gy, gz]
        records.append((raw[0], raw[1], raw[2], raw[4], raw[5], raw[6]))

        next_t += dt
        sleep_dur = next_t - time.perf_counter()
        if sleep_dur > 0:
            time.sleep(sleep_dur)

    # Lưu tệp định dạng 6 cột nguyên bản chuẩn SisFall kèm dấu ';' ở cuối dòng
    with open(file_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(f"{r[0]}, {r[1]}, {r[2]}, {r[3]}, {r[4]}, {r[5]};\n")

    print(f"✅ ĐÃ HOÀN TẤT & LƯU TỆP: {file_path}")

if __name__ == "__main__":
    init_mpu()
    # Ví dụ: Thu thập 1 kịch bản đi bộ D01 trong 15 giây
    record_activity("D01", "SUB01", trial_no=1, duration_sec=15.0)
```

---

## 8. Checklist Xử lý Lỗi Thường gặp (Troubleshooting)

1. **Lệnh `i2cdetect -y 1` không hiện số `68` (Bảng toàn dấu `--`):**
   * *Nguyên nhân 1:* Dây Dupont tiếp xúc lỏng. Rút ra cắm lại chặt chân SDA (Pin 3) và SCL (Pin 5).
   * *Nguyên nhân 2:* Mối hàn chân bị nguội hoặc đứt ngầm.
   * *Nguyên nhân 3:* Đèn LED đỏ trên MPU6050 không sáng $\implies$ Kiểm tra chân VCC (Pin 1) và GND (Pin 6).
2. **Lệnh `i2cdetect` bị đơ/treo vài giây mới chạy xong:**
   * Do đường truyền SDA hoặc SCL bị chập xuống đất (GND). Kiểm tra mối hàn xem có bị dính thiếc sang nhau không.
3. **Giá trị đọc ra toàn số `0` hoặc báo lỗi `OSError: [Errno 121] Remote I/O error`:**
   * MPU6050 chưa thoát chế độ ngủ (Sleep). Đảm bảo dòng lệnh `bus.write_byte_data(ADDR, 0x6B, 0x01)` được chạy đầu tiên.
4. **Trục Y không đạt xấp xỉ 1.0g khi đứng yên:**
   * Hãy kiểm tra chiều đặt của cảm biến trên cơ thể. Nếu cảm biến bị lộn ngược, giá trị sẽ là $-1.0g$. Hãy điều chỉnh lại chiều mũi tên in trên board cảm biến.
