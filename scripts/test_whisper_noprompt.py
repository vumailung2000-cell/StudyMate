
from pathlib import Path
import time
import torch
import whisper

from opencc import OpenCC


# 1. Duong dan
ROOT = Path(__file__).resolve().parent.parent

AUDIO_FILE = ROOT / "audio" / "powerbi_test.wav"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

if not AUDIO_FILE.exists():
    raise FileNotFoundError(
        f"Khong tim thay file: {AUDIO_FILE}"
    )


# 2. Kiem tra GPU
if not torch.cuda.is_available():
    raise RuntimeError("CUDA khong kha dung.")

print("GPU:", torch.cuda.get_device_name(0))


# 3. Tai Whisper Small
print("\nDang tai Whisper Small...")

model = whisper.load_model(
    "small",
    device="cuda"
)

print("Da tai mo hinh.")


# 4. Nhan dang KHONG dung initial_prompt
print("\nDang nhan dang am thanh...")

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

start_time = time.perf_counter()

result = model.transcribe(
    str(AUDIO_FILE),

    language="zh",
    task="transcribe",

   temperature=(0.0, 0.2, 0.4, 0.6, 0.8),

    condition_on_previous_text=False,

    compression_ratio_threshold=2.4,
    logprob_threshold=-1.0,
    no_speech_threshold=0.6,

    beam_size=5,
    fp16=False,
    verbose=True,
)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time


# 5. Lay van ban
transcript_raw = result["text"].strip()

converter = OpenCC("s2twp")
transcript_traditional = converter.convert(
    transcript_raw
)


# 6. Luu ket qua rieng
raw_file = RESULT_DIR / "whisper_small_noprompt_raw.txt"

traditional_file = (
    RESULT_DIR / "whisper_small_noprompt_traditional.txt"
)

raw_file.write_text(
    transcript_raw + "\n",
    encoding="utf-8"
)

traditional_file.write_text(
    transcript_traditional + "\n",
    encoding="utf-8"
)


# 7. In thong tin tung doan
print("\n========== CHI TIET CAC DOAN ==========")

for i, segment in enumerate(result.get("segments", []), 1):
    print(
        f"\nDoan {i}: "
        f"{segment['start']:.2f}s - "
        f"{segment['end']:.2f}s"
    )

    print("Text:", segment["text"])

    print(
        "No speech probability:",
        round(segment.get("no_speech_prob", 0), 4)
    )

    print(
        "Average log probability:",
        round(segment.get("avg_logprob", 0), 4)
    )

    print(
        "Compression ratio:",
        round(segment.get("compression_ratio", 0), 4)
    )


# 8. Thong ke GPU
peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**2
)


# 9. In ket qua tong hop
print("\n========== WHISPER SMALL NO PROMPT ==========")

print("\nBan nhan dang goc:")
print(transcript_raw)

print("\nBan tieng Trung phon the Dai Loan:")
print(transcript_traditional)

print("\nThoi gian:", round(elapsed, 2), "giay")

print("GPU memory peak:", round(peak_memory, 2), "MB")

print("\nDa luu:")
print(raw_file)
print(traditional_file)
