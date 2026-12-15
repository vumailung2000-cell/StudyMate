
from pathlib import Path
import time
import torch

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from opencc import OpenCC


# 1. Duong dan du an va file am thanh
ROOT = Path(__file__).resolve().parent.parent
AUDIO_FILE = ROOT / "audio" / "powerbi_test.wav"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

if not AUDIO_FILE.exists():
    raise FileNotFoundError(f"Khong tim thay file: {AUDIO_FILE}")


# 2. Kiem tra GPU
if not torch.cuda.is_available():
    raise RuntimeError("CUDA khong kha dung. Hay kiem tra PyTorch va GPU.")

print("GPU:", torch.cuda.get_device_name(0))


# 3. Tai mo hinh SenseVoiceSmall
print("\nDang tai SenseVoiceSmall...")

model = AutoModel(
    model="iic/SenseVoiceSmall",
    trust_remote_code=True,
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
    device="cuda:0",
)

print("Da tai mo hinh.")


# 4. Chay nhan dang
print("\nDang nhan dang am thanh...")
torch.cuda.reset_peak_memory_stats()

start_time = time.perf_counter()

result = model.generate(
    input=str(AUDIO_FILE),
    cache={},
    language="zh",
    use_itn=True,
    batch_size_s=60,
    merge_vad=True,
)

elapsed = time.perf_counter() - start_time

# 5. Lay ket qua va xu ly van ban
transcript_raw = result[0]["text"]
transcript_simplified = rich_transcription_postprocess(
    transcript_raw
)

converter = OpenCC("s2twp")
transcript_traditional = converter.convert(
    transcript_simplified
)

# 6. Luu hai phien ban
simplified_file = RESULT_DIR / "sensevoice_simplified.txt"
traditional_file = RESULT_DIR / "sensevoice_traditional.txt"

simplified_file.write_text(
    transcript_simplified + "\n",
    encoding="utf-8"
)

traditional_file.write_text(
    transcript_traditional + "\n",
    encoding="utf-8"
)

# 7. Thong ke
peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**2
)

print("\n========== KET QUA ==========")
print("\nBan nhan dang:")
print(transcript_simplified)

print("\nBan tieng Trung phon the Dai Loan:")
print(transcript_traditional)

print("\nThoi gian nhan dang:", round(elapsed, 2), "giay")
print("GPU memory peak:", round(peak_memory, 2), "MB")

print("\nDa luu:")
print(simplified_file)
print(traditional_file)
