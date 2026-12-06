import pandas as pd
import numpy as np
import glob
from pathlib import Path

# Cấu hình đường dẫn
DATA_DIR = Path(r"d:\Practice_Lab_ML_Foundation\sisfall_fall_detection\data\raw\SisFall_Resample_Test")

file_paths = list(DATA_DIR.glob("**/*.txt"))
print(f"Tổng số file tìm thấy: {len(file_paths)}")

profiling_results = []
short_files = []
missing_data_files = []

for file_path in file_paths:
    filename = file_path.name
    activity_type = "Fall" if filename.startswith("F") else "ADL"
    subject_type = "Young" if "SA" in filename else "Elderly"
    
    try:
        with open(file_path, "r") as f:
            lines = f.readlines()
        
        total_rows = len(lines)
        duration_sec = total_rows / 200.0
        
        if duration_sec < 5:
            short_files.append((filename, duration_sec))
            
        cleaned_lines = [line.strip().replace(";", "") for line in lines]
        df = pd.DataFrame([x.split(',') for x in cleaned_lines], dtype=float)
        
        x, y, z = df[0], df[1], df[2]
        
        zeros_mask = (x == 0) & (y == 0) & (z == 0)
        
        if zeros_mask.any():
            missing_data_files.append((filename, zeros_mask.sum()))
            
        profiling_results.append({
            "filename": filename,
            "activity_type": activity_type,
            "subject_type": subject_type,
            "duration": duration_sec,
            "total_rows": total_rows
        })
    except Exception as e:
        print(f"Lỗi đọc file {filename}: {e}")

df_profiles = pd.DataFrame(profiling_results)

print("=== BÁO CÁO TOÀN VẸN HỆ THỐNG ===")
print(f"Số lượng file có thời lượng < 5 giây: {len(short_files)}")
if short_files:
    print(f"Ví dụ vài file ngắn: {short_files[:5]}")
    
print(f"Số lượng file có lỗi dữ liệu khuyết thiếu ngầm (0,0,0): {len(missing_data_files)}")
if missing_data_files:
    print(f"Ví dụ vài file lỗi: {missing_data_files[:5]}")

print("\n=== PHÂN TÍCH MẤT CÂN BẰNG HẠNG MỤC ===")
if not df_profiles.empty:
    class_imbalance = pd.crosstab(df_profiles['subject_type'], df_profiles['activity_type'], margins=True)
    print(class_imbalance)
