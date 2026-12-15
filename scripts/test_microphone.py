
from pathlib import Path
import time

import numpy as np
import sounddevice as sd
import soundfile as sf


# ==================================
# 1. CAU HINH
# ==================================

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FILE = ROOT / "audio" / "mic_test_soundpeats.wav"

INPUT_DEVICE = 1
SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 15


# ==================================
# 2. KIEM TRA MICRO
# ==================================

print("Microphone:")
print(sd.query_devices(INPUT_DEVICE))

sd.check_input_settings(
    device=INPUT_DEVICE,
    channels=CHANNELS,
    dtype="float32",
    samplerate=SAMPLE_RATE,
)

print("\nMicrophone is ready.")


# ==================================
# 3. THU AM
# ==================================

input(
    "\nNhan ENTER de bat dau ghi am 15 giay..."
)

for i in [3, 2, 1]:
    print(i)
    time.sleep(1)

print("\nDANG GHI AM...")
print("Hay noi mot vai cau bang tieng Trung.")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="float32",
    device=INPUT_DEVICE,
)

sd.wait()

print("Da ket thuc ghi am.")


# ==================================
# 4. KIEM TRA CHAT LUONG AM THANH
# ==================================

peak = float(np.max(np.abs(audio)))

rms = float(
    np.sqrt(np.mean(np.square(audio)))
)

print("\n========== AUDIO REPORT ==========")
print("Duration:", DURATION, "seconds")
print("Sample rate:", SAMPLE_RATE)
print("Peak:", round(peak, 5))
print("RMS:", round(rms, 5))


if rms < 0.002:
    print("WARNING: Am thanh rat nho hoac gan nhu im lang.")
else:
    print("Audio signal detected.")


# ==================================
# 5. LUU WAV
# ==================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

sf.write(
    str(OUTPUT_FILE),
    audio,
    SAMPLE_RATE,
)

print("\nSaved:", OUTPUT_FILE)
print("Microphone test completed.")
