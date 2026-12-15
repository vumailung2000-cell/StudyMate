from pathlib import Path
import os
import sysconfig
import time

# Fix CUDA DLL loading on Windows
SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])
TORCH_LIB = SITE_PACKAGES / "torch" / "lib"

_CUDA_DLL_HANDLE = None

if TORCH_LIB.exists():
    os.environ["PATH"] = (
        str(TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")
    )
    _CUDA_DLL_HANDLE = os.add_dll_directory(str(TORCH_LIB))

from faster_whisper import WhisperModel
from opencc import OpenCC

ROOT = Path(__file__).resolve().parent.parent
AUDIO_FILE = ROOT / "audio" / "mic_test_soundpeats.wav"
MODEL_DIR = ROOT / "models" / "breeze-asr-25-ct2" / "int8_float16"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

if not AUDIO_FILE.exists():
    raise FileNotFoundError(f"Audio not found: {AUDIO_FILE}")

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_DIR}")

print("Loading Breeze ASR 25...")
start_load = time.time()

model = WhisperModel(
    str(MODEL_DIR),
    device="cuda",
    compute_type="int8_float16"
)

load_time = time.time() - start_load
print(f"Model loaded in {load_time:.2f} seconds.")

print("Recognizing microphone recording...")
start_asr = time.time()

segments, info = model.transcribe(
    str(AUDIO_FILE),
    language="zh",
    task="transcribe",
    beam_size=5,
    vad_filter=True,
    condition_on_previous_text=False
)

segments = list(segments)
raw_text = "".join(segment.text for segment in segments).strip()

asr_time = time.time() - start_asr

traditional_text = OpenCC("s2twp").convert(raw_text)

raw_file = RESULT_DIR / "mic_test_breeze_raw.txt"
traditional_file = RESULT_DIR / "mic_test_breeze_traditional.txt"

raw_file.write_text(raw_text, encoding="utf-8-sig")
traditional_file.write_text(traditional_text, encoding="utf-8-sig")

print("\n========== ASR REPORT ==========")
print(f"Detected language: {info.language}")
print(f"Audio duration: {info.duration:.2f} seconds")
print(f"Recognition time: {asr_time:.2f} seconds")
print(f"Raw result: {raw_file}")
print(f"Traditional Chinese result: {traditional_file}")
print("\n========== TRANSCRIPTION ==========")
print(traditional_text)
