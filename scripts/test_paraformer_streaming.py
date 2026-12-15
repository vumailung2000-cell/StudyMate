
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from funasr import AutoModel
from opencc import OpenCC


# ==========================================
# 1. DUONG DAN
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

AUDIO_FILE = ROOT / "audio" / "powerbi_test.wav"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

if not AUDIO_FILE.exists():
    raise FileNotFoundError(
        f"Khong tim thay file: {AUDIO_FILE}"
    )


# ==========================================
# 2. DOC AM THANH
# ==========================================

audio, sample_rate = sf.read(
    str(AUDIO_FILE),
    dtype="float32"
)

if audio.ndim == 2:
    audio = audio.mean(axis=1)

if sample_rate != 16000:
    raise ValueError(
        "Audio phai la mono 16kHz WAV."
    )

if len(audio) == 0:
    raise ValueError("File audio dang rong.")


# Chi thu 60 giay dau tien
MAX_TEST_SECONDS = 60

audio = audio[:sample_rate * MAX_TEST_SECONDS]

audio_duration = len(audio) / sample_rate

print("Audio duration:", round(audio_duration, 2), "seconds")
print("Sample rate:", sample_rate)


# ==========================================
# 3. KIEM TRA GPU
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA khong kha dung.")

print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 4. NAP MO HINH STREAMING
# ==========================================

print("\nDang nap Paraformer Streaming...")

load_start = time.perf_counter()

model = AutoModel(
    model="funasr/paraformer-zh-streaming",
    model_revision="apache-2.0-20260804",
    hub="hf",
    device="cuda",
    disable_update=True,
)

load_time = time.perf_counter() - load_start

print("Da nap mo hinh.")
print("Loading time:", round(load_time, 2), "seconds")


# ==========================================
# 5. CAU HINH CHUNK
# ==========================================

# [lookback, chunk, lookahead]
# Moi frame tuong ung 60ms

chunk_size = [0, 10, 5]

# 10 frames x 60ms = 600ms
chunk_stride = chunk_size[1] * 960

cache = {}

output_parts = []


# ==========================================
# 6. CHAY GIA LAP STREAMING
# ==========================================

print("\nBat dau xu ly tung chunk...")
print("\n========== STREAMING OUTPUT ==========\n")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

torch.cuda.synchronize()

start_time = time.perf_counter()

number_of_chunks = (
    len(audio) + chunk_stride - 1
) // chunk_stride

for index, start in enumerate(
    range(0, len(audio), chunk_stride)
):

    end = min(
        start + chunk_stride,
        len(audio)
    )

    chunk = audio[start:end]

    is_final = (
        index == number_of_chunks - 1
    )

    result = model.generate(
        input=chunk,
        cache=cache,
        is_final=is_final,
        chunk_size=chunk_size,
        encoder_chunk_look_back=4,
        decoder_chunk_look_back=1,
    )

    if result and result[0].get("text"):
        new_text = result[0]["text"]

        output_parts.append(new_text)

        print(
            new_text,
            end="",
            flush=True
        )


torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time


# ==========================================
# 7. TONG HOP VAN BAN
# ==========================================

transcript_raw = "".join(output_parts).strip()

if not transcript_raw:
    raise RuntimeError(
        "Streaming model khong tao ra van ban."
    )

converter = OpenCC("s2twp")

transcript_traditional = converter.convert(
    transcript_raw
)


# ==========================================
# 8. LUU KET QUA
# ==========================================

raw_file = (
    RESULT_DIR / "paraformer_streaming_60s_raw.txt"
)

traditional_file = (
    RESULT_DIR / "paraformer_streaming_60s_traditional.txt"
)

raw_file.write_text(
    transcript_raw + "\n",
    encoding="utf-8"
)

traditional_file.write_text(
    transcript_traditional + "\n",
    encoding="utf-8"
)


# ==========================================
# 9. THONG KE
# ==========================================

peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**2
)

print("\n\n========== STREAMING REPORT ==========")

print("Chunks:", number_of_chunks)
print("Audio:", round(audio_duration, 2), "seconds")
print("Processing:", round(elapsed, 2), "seconds")

print(
    "Realtime factor:",
    round(elapsed / audio_duration, 3)
)

print(
    "GPU memory peak:",
    round(peak_memory, 2),
    "MB"
)

print("\nTraditional Chinese:")
print(transcript_traditional)

print("\nSaved files:")
print(raw_file)
print(traditional_file)

print("\nStreaming test completed.")
