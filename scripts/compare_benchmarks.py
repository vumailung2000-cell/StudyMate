import json
import re
from pathlib import Path

FILES = [
    r".\benchmark_out\breeze_int8.json",
    r".\benchmark_out\breeze_int8_prompt.json",
    r".\benchmark_out\qwen3_06b.json",
]

# Các cặp (từ đúng, từ từng bị nghe nhầm) và thuật ngữ Power BI trọng tâm
CHECK_TERMS = [
    "直條圖", "紙條圖",
    "圖例", "圖利",
    "加總", "家種",
    "資料表", "關聯", "篩選器", "儀表板", "銷售總額", "視覺化",
    "Power BI", "Excel", "Dashboard",
    "資料資料",
]

PUNCT_PATTERN = re.compile(r"[，。、？！；：,.?!;:]")

records = []
for f in FILES:
    p = Path(f)
    if p.exists():
        records.append(json.loads(p.read_text(encoding="utf-8")))

if not records:
    print("Chưa tìm thấy file JSON nào trong .\\benchmark_out\\")
    raise SystemExit(1)

print("\n=== 1. SO SÁNH HIỆU NĂNG ===")
header = f"{'Mô hình':<32} | {'Nạp(s)':>6} | {'Chạy(s)':>7} | {'Tốc độ':>6} | {'RTF':>6} | {'VRAM(MB)':>8} | {'Ký tự':>6} | {'Dấu câu':>7}"
print(header)
print("-" * len(header))
for r in records:
    txt = r["text_traditional"]
    puncts = len(PUNCT_PATTERN.findall(txt))
    print(
        f"{r['model']:<32} | {r['load_sec']:>6.2f} | {r['inference_sec']:>7.2f} | "
        f"{r['speed_x']:>5.2f}x | {r['rtf']:>6.4f} | {r['peak_vram_mb']:>8} | "
        f"{len(txt):>6} | {puncts:>7}"
    )

print("\n=== 2. KIỂM TRA THUẬT NGỮ POWER BI & LỖI ĐỒNG ÂM (số lần xuất hiện) ===")
term_header = f"{'Từ khóa / Lỗi':<16}" + "".join(f" | {r['model'][:22]:>22}" for r in records)
print(term_header)
print("-" * len(term_header))
for term in CHECK_TERMS:
    row = f"{term:<16}"
    for r in records:
        count = r["text_traditional"].lower().count(term.lower())
        row += f" | {count:>22}"
    print(row)