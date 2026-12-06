import json

with open('notebooks/2.0-preprocessing-and-modeling.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print('Total cells:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    first = c['source'][0].strip() if c['source'] else 'EMPTY'
    print(f"Cell {i:2d} ({c['cell_type']:8s}): {first[:75]}")

print("\n--- Verifying Section 9 in Cell 2 ---")
c2_text = ''.join(nb['cells'][2]['source'])
assert "## 9. Phân Tích Chuyên Sâu & Tối Ưu Hóa Bước 4" in c2_text
print("Section 9 verified in Cell 2!")

print("\n--- Verifying Section 5 in Cell 20 ---")
c20_text = ''.join(nb['cells'][20]['source'])
assert "BẢNG ĐỐI CHỨNG NĂNG LỰC KHỬ BÁO ĐỘNG GIẢ" in c20_text
assert "Đạt Chuẩn < 5 FP?" in c20_text
print("Section 5 verified in Cell 20!")
