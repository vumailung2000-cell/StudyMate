
from pathlib import Path
import time
import torch
import whisper

from opencc import OpenCC


# 1. Duong dan du an
ROOT = Path(__file__).resolve().parent.parent

AUDIO_FILE = ROOT / "audio" / "powerbi_test.wav"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

if not AUDIO_FILE.exists():
    raise FileNotFoundError(
        f"Khong tim thay file am thanh: {AUDIO_FILE}"
    )


# 2. Kiem tra GPU
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA khong kha dung. Hay kiem tra GPU."
    )

print("GPU:", torch.cuda.get_device_name(0))


# 3. Tai Whisper Small
print("\nDang tai mo hinh Whisper Small...")

model = whisper.load_model(
    "small",
    device="cuda"
)

print("Da tai mo hinh Whisper Small.")


# 4. Tu vung chuyen nganh cua bai giang
initial_prompt = """
以下是台灣繁體中文的資訊管理課程內容。
課程可能包含以下專有名詞：
Power BI、Microsoft Power BI、Superstore、
銷售資料、資料表、資料模型、資料視覺化、
圖表、報表、資料清理、欄位、度量值、
Power Query、DAX、Excel。
請依照實際語音進行辨識。
"""


# 5. Nhan dang am thanh
print("\nDang nhan dang am thanh...")

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

start_time = time.perf_counter()

result = model.transcribe(
    str(AUDIO_FILE),

    language="zh",
    task="transcribe",

    initial_prompt=initial_prompt,

    temperature=0,
    beam_size=5,

    fp16=True,
    verbose=False,
)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time


# 6. Lay ket qua
transcript_raw = result["text"].strip()

converter = OpenCC("s2twp")

transcript_traditional = converter.convert(
    transcript_raw
)


# 7. Luu ket qua
raw_file = RESULT_DIR / "whisper_small_raw.txt"

traditional_file = (
    RESULT_DIR / "whisper_small_traditional.txt"
)

raw_file.write_text(
    transcript_raw + "\n",
    encoding="utf-8"
)

traditional_file.write_text(
    transcript_traditional + "\n",
    encoding="utf-8"
)


# 8. Thong ke GPU
peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**2
)


# 9. In ket qua
print("\n========== WHISPER SMALL ==========")

print("\nNgon ngu nhan dien:")
print(result.get("language"))

print("\nBan nhan dang goc:")
print(transcript_raw)

print("\nBan tieng Trung phon the Dai Loan:")
print(transcript_traditional)

print("\nThoi gian nhan dang:")
print(round(elapsed, 2), "giay")

print("\nGPU memory peak:")
print(round(peak_memory, 2), "MB")

print("\nDa luu file:")
print(raw_file)
print(traditional_file)
