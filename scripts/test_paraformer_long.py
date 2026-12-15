
from pathlib import Path
import time
import torch

from funasr import AutoModel
from opencc import OpenCC


# =========================================
# 1. DUONG DAN
# =========================================

ROOT = Path(__file__).resolve().parent.parent

AUDIO_FILE = ROOT / "audio" / "powerbi_test.wav"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = RESULT_DIR / "paraformer_full_raw.txt"
TRAD_FILE = RESULT_DIR / "paraformer_full_traditional.txt"

if not AUDIO_FILE.exists():
    raise FileNotFoundError(
        f"Khong tim thay audio: {AUDIO_FILE}"
    )


# =========================================
# 2. KIEM TRA GPU
# =========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA khong kha dung.")

print("GPU:", torch.cuda.get_device_name(0))


# =========================================
# 3. TRANH DUNG NHAM FILE KET QUA CU
# =========================================

for path in [RAW_FILE, TRAD_FILE]:
    if path.exists():
        backup = path.with_name(
            path.stem + "_previous" + path.suffix
        )

        if backup.exists():
            backup.unlink()

        path.replace(backup)

print("Da kiem tra file ket qua cu.")


# =========================================
# 4. NAP PARAFORMER VA VAD
# =========================================

print("\nDang nap Paraformer va VAD...")

model = AutoModel(
    model="funasr/paraformer-zh",
    hub="hf",

    device="cuda:0",

    # VAD chay tren CPU de tiet kiem VRAM
    vad_model="fsmn-vad",

    vad_kwargs={
        "device": "cpu",
        "hub": "ms",
        "max_single_segment_time": 30000,
    },

    disable_update=True,
    trust_remote_code=False,
)

print("Da nap mo hinh.")


# =========================================
# 5. NHAN DANG FILE DAI
# =========================================

print("\nDang nhan dang audio bang VAD...")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start_time = time.perf_counter()

try:
    results = model.generate(
        input=str(AUDIO_FILE),

        # Ngan sach thoi luong cho batch (giay)
        batch_size_s=30,

        # Nguong batch nho de giam ap luc VRAM
        batch_size_threshold_s=10,
    )

    torch.cuda.synchronize()

except torch.cuda.OutOfMemoryError:
    print("\nLOI: GPU HET BO NHO.")
    print("Paraformer chua xu ly duoc file dai voi cau hinh nay.")
    raise

elapsed = time.perf_counter() - start_time


# =========================================
# 6. LAY KET QUA
# =========================================

if not results:
    raise RuntimeError("Paraformer khong tra ve ket qua.")

text_parts = [
    item.get("text", "").strip()
    for item in results
]

transcript_raw = "".join(text_parts)

if not transcript_raw:
    raise RuntimeError("Van ban nhan dang dang rong.")


# =========================================
# 7. CHUYEN SANG PHON THE DAI LOAN
# =========================================

converter = OpenCC("s2twp")

transcript_traditional = converter.convert(
    transcript_raw
)


# =========================================
# 8. LUU KET QUA SAU KHI NHAN DANG THANH CONG
# =========================================

RAW_FILE.write_text(
    transcript_raw + "\n",
    encoding="utf-8"
)

TRAD_FILE.write_text(
    transcript_traditional + "\n",
    encoding="utf-8"
)


# =========================================
# 9. THONG KE
# =========================================

peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**2
)

print("\n========== PARAFORMER LONG AUDIO ==========")

print("\nBan goc:")
print(transcript_raw[:2000])

print("\nBan tieng Trung phon the:")
print(transcript_traditional[:2000])

print("\nTong so ky tu:", len(transcript_raw))
print("Thoi gian nhan dang:", round(elapsed, 2), "giay")
print("GPU memory peak:", round(peak_memory, 2), "MB")

print("\nDa luu:")
print(RAW_FILE)
print(TRAD_FILE)

print("\nHoan thanh.")
