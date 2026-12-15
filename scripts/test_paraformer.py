
from pathlib import Path
import os
import time
import torch

# ==========================================
# 1. Project configuration
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

AUDIO_FILE = PROJECT_DIR / "audio" / "powerbi_test.wav"
RESULT_FILE = PROJECT_DIR / "results" / "powerbi_test.txt"

MODEL_CACHE = PROJECT_DIR / "models" / "huggingface"

MODEL_CACHE.mkdir(parents=True, exist_ok=True)
RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Keep downloaded Hugging Face files on drive D.
os.environ["HF_HOME"] = str(MODEL_CACHE)

# ==========================================
# 2. Check input audio
# ==========================================

if not AUDIO_FILE.exists():
    raise FileNotFoundError(
        f"Audio file not found: {AUDIO_FILE}"
    )

# ==========================================
# 3. Check GPU
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Check PyTorch installation."
    )

print("=" * 50)
print("STUDYMATE - ASR TEST")
print("=" * 50)

print("GPU:", torch.cuda.get_device_name(0))
print("Audio:", AUDIO_FILE.name)

# ==========================================
# 4. Load existing pretrained FunASR model
# ==========================================

from funasr import AutoModel
from opencc import OpenCC

print("\nLoading Paraformer-zh...")
print("First run downloads pretrained model files.")

model = AutoModel(
    model="funasr/paraformer-zh",
    hub="hf",
    device="cuda"
)

print("\nModel loaded successfully!")

# ==========================================
# 5. Run speech recognition
# ==========================================

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

start_time = time.perf_counter()

result = model.generate(
    input=str(AUDIO_FILE)
)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time

# ==========================================
# 6. Extract transcript
# ==========================================

if not result or "text" not in result[0]:
    raise RuntimeError(
        f"ASR returned an unexpected result: {result}"
    )

# Original ASR output (Simplified Chinese)
transcript_simplified = result[0]["text"]

# Convert Simplified Chinese to Taiwan Traditional Chinese
converter = OpenCC("s2twp")

transcript_traditional = converter.convert(
    transcript_simplified
)

# ==========================================
# 7. Save transcript
# ==========================================

# Save original ASR result
RAW_RESULT_FILE = RESULT_FILE.with_name(
    RESULT_FILE.stem + "_simplified.txt"
)

RAW_RESULT_FILE.write_text(
    transcript_simplified + "\n",
    encoding="utf-8"
)

# Save Taiwan Traditional Chinese result
RESULT_FILE.write_text(
    transcript_traditional + "\n",
    encoding="utf-8"
)

peak_vram = (
    torch.cuda.max_memory_allocated() / (1024 ** 2)
)

# ==========================================
# 8. Display results
# ==========================================

print("\n" + "=" * 50)
print("RECOGNITION RESULT")
print("=" * 50)

print("Original Simplified Chinese:")
print(transcript_simplified)

print("\nTaiwan Traditional Chinese:")
print(transcript_traditional)

print("\nSaved Traditional:", RESULT_FILE)
print("Saved Original:", RAW_RESULT_FILE)

print("\nProcessing time:", round(elapsed, 2), "seconds")
print("Peak allocated VRAM:", round(peak_vram, 2), "MB")
print("Saved to:", RESULT_FILE)

print("\nASR TEST COMPLETED SUCCESSFULLY")
