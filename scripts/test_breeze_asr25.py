
from pathlib import Path
import os
import time

# ==================================================
# 1. DUONG DAN DU AN
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

AUDIO_FILE = ROOT / "audio" / "powerbi_test.wav"

MODEL_ROOT = ROOT / "models" / "breeze-asr-25-ct2"

MODEL_DIR = MODEL_ROOT / "int8_float16"

RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ROOT.mkdir(parents=True, exist_ok=True)

# Luu cache Hugging Face tren o D
os.environ["HF_HOME"] = str(ROOT / "models" / "hf_cache")


# ==================================================
# 2. KIEM TRA FILE AM THANH
# ==================================================

if not AUDIO_FILE.exists():
    raise FileNotFoundError(
        f"Khong tim thay audio: {AUDIO_FILE}"
    )

print("Audio:", AUDIO_FILE)


# ==================================================
# 3. IMPORT CAC THU VIEN
# ==================================================

import torch
import ctranslate2

from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel


# ==================================================
# 4. KIEM TRA GPU
# ==================================================

if ctranslate2.get_cuda_device_count() < 1:
    raise RuntimeError(
        "CTranslate2 khong tim thay GPU CUDA."
    )

print("\nGPU:", torch.cuda.get_device_name(0))

print(
    "Compute capability:",
    torch.cuda.get_device_capability(0)
)

supported_types = ctranslate2.get_supported_compute_types(
    "cuda"
)

print("CUDA supported types:", supported_types)

if "int8_float16" not in supported_types:
    raise RuntimeError(
        "GPU khong ho tro int8_float16."
    )


# ==================================================
# 5. TAI MO HINH DA CHUYEN DOI SAN
# ==================================================

MODEL_REPO = "shdennlin/breeze-asr-25-ct2"

required_file = MODEL_DIR / "model.bin"

if not required_file.exists():

    print("\nDang tai Breeze ASR 25 INT8 + FP16...")
    print("Chi tai thu muc int8_float16.")

    snapshot_download(
        repo_id=MODEL_REPO,
        allow_patterns=["int8_float16/*"],
        local_dir=str(MODEL_ROOT),
    )

else:
    print("\nMo hinh da co tren may, khong tai lai.")


# ==================================================
# 6. KIEM TRA CAC FILE MO HINH
# ==================================================

required_files = [
    "model.bin",
    "config.json",
    "tokenizer.json",
    "preprocessor_config.json",
    "vocabulary.json",
]

for filename in required_files:
    file_path = MODEL_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Thieu file mo hinh: {file_path}"
        )

print("\nDa kiem tra cac file mo hinh.")


# ==================================================
# 7. NAP MO HINH
# ==================================================

print("\nDang nap Breeze ASR 25...")

load_start = time.perf_counter()

model = WhisperModel(
    str(MODEL_DIR),
    device="cuda",
    compute_type="default",
    cpu_threads=4,
    num_workers=1,
)

load_time = time.perf_counter() - load_start

print("Da nap mo hinh thanh cong.")
print("Thoi gian nap:", round(load_time, 2), "giay")


# ==================================================
# 8. NHAN DANG AM THANH
# ==================================================

print("\nDang nhan dang audio 60 giay...")

start_time = time.perf_counter()

segments, info = model.transcribe(
    str(AUDIO_FILE),

    language="zh",
    task="transcribe",

    beam_size=1,

    condition_on_previous_text=False,

    vad_filter=True,

    vad_parameters={
        "min_silence_duration_ms": 500
    },

    temperature=0.0,
)

# Quan trong: chuyen generator thanh list
# de thuc su thuc hien nhan dang
segments = list(segments)

elapsed = time.perf_counter() - start_time


# ==================================================
# 9. TONG HOP KET QUA
# ==================================================

if not segments:
    raise RuntimeError(
        "Mo hinh khong tao ra ket qua nhan dang."
    )

transcript = "".join(
    segment.text for segment in segments
).strip()

if not transcript:
    raise RuntimeError(
        "Van ban nhan dang dang rong."
    )


# ==================================================
# 10. LUU KET QUA
# ==================================================

TEXT_FILE = RESULT_DIR / "breeze_asr25_raw.txt"

SEGMENT_FILE = (
    RESULT_DIR / "breeze_asr25_segments.txt"
)

INFO_FILE = RESULT_DIR / "breeze_asr25_info.txt"


TEXT_FILE.write_text(
    transcript + "\n",
    encoding="utf-8"
)

segment_lines = []

for segment in segments:
    line = (
        f"[{segment.start:.2f}s --> "
        f"{segment.end:.2f}s] "
        f"{segment.text.strip()}"
    )

    segment_lines.append(line)

SEGMENT_FILE.write_text(
    "\n".join(segment_lines) + "\n",
    encoding="utf-8"
)


# ==================================================
# 11. LUU THONG TIN THU NGHIEM
# ==================================================

info_text = f"""
Model: MediaTek-Research/Breeze-ASR-25
CTranslate2 repository: {MODEL_REPO}
Quantization folder: int8_float16

GPU: {torch.cuda.get_device_name(0)}
Compute capability: {torch.cuda.get_device_capability(0)}

Detected language: {info.language}
Language probability: {info.language_probability:.4f}

Model loading time: {load_time:.2f} seconds
Transcription time: {elapsed:.2f} seconds

Audio: {AUDIO_FILE}
"""

INFO_FILE.write_text(
    info_text,
    encoding="utf-8"
)


# ==================================================
# 12. IN KET QUA
# ==================================================

print("\n========== BREEZE ASR 25 ==========")

print("\nDetected language:")
print(info.language)

print("\nLanguage probability:")
print(round(info.language_probability, 4))

print("\nTranscript:")
print(transcript)

print("\n========== THONG KE ==========")

print("Model loading:", round(load_time, 2), "giay")
print("Transcription:", round(elapsed, 2), "giay")
print("Segments:", len(segments))

print("\n========== FILE DA LUU ==========")

print(TEXT_FILE)
print(SEGMENT_FILE)
print(INFO_FILE)

print("\nHoan thanh thu nghiem Breeze ASR 25.")
