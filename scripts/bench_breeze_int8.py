import argparse
import json
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    ASR_COMPUTE_TYPE,
    ASR_LANGUAGE,
    ASR_TASK,
    ASR_BEAM_SIZE,
    ASR_VAD_FILTER,
    ASR_CONDITION_ON_PREVIOUS_TEXT,
    DEFAULT_HOTWORDS,
    OPENCC_CONFIG,
)

from opencc import OpenCC


def setup_cuda_dlls():
    """Thêm thư mục DLL của PyTorch vào đường dẫn Windows để CTranslate2 nhận GPU."""
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.exists():
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))


class VRAMMonitor:
    """Theo dõi mức sử dụng VRAM cao nhất (MB) qua nvidia-smi mỗi 1 giây."""
    def __init__(self):
        self.peak_mb = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _read_mb(self):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return int(out.strip().splitlines()[0])
        except Exception:
            return 0

    def _poll(self):
        while not self._stop.is_set():
            val = self._read_mb()
            if val > self.peak_mb:
                self.peak_mb = val
            self._stop.wait(1.0)

    def start(self):
        self.peak_mb = self._read_mb()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        return self.peak_mb


def get_wav_duration(wav_path: str) -> float:
    with wave.open(wav_path, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", default=r".\benchmark_out\Thu_nghiem_16k.wav")
    parser.add_argument("--model", required=True, help="Đường dẫn thư mục model CTranslate2 của Breeze ASR 25")
    parser.add_argument(
        "--compute-type",
        default=ASR_COMPUTE_TYPE,
        choices=["int8", "float32", "int8_float32"],
    )
    parser.add_argument(
        "--hotwords",
        default=DEFAULT_HOTWORDS,
        help="Danh sách thuật ngữ dùng chung với API và chương trình nhận diện.",
    )
    parser.add_argument(
        "--prompt",
        default="",
        help="Initial prompt tùy chọn cho một thí nghiệm riêng.",
    )
    parser.add_argument("--out", default=r".\benchmark_out\breeze_int8.json")
    args = parser.parse_args()

    setup_cuda_dlls()
    from faster_whisper import WhisperModel

    duration = get_wav_duration(args.wav)
    cc = OpenCC(OPENCC_CONFIG)

    monitor = VRAMMonitor()
    monitor.start()

    t0 = time.perf_counter()
    model = WhisperModel(args.model, device="cuda", compute_type=args.compute_type)
    load_sec = time.perf_counter() - t0
    print(f"[Breeze-{args.compute_type}] Nạp mô hình: {load_sec:.2f}s")

    t1 = time.perf_counter()
    segments_iter, info = model.transcribe(
        args.wav,
        language=ASR_LANGUAGE,
        task=ASR_TASK,
        beam_size=ASR_BEAM_SIZE,
        vad_filter=ASR_VAD_FILTER,
        hotwords=args.hotwords or None,
        initial_prompt=args.prompt if args.prompt else None,
        condition_on_previous_text=ASR_CONDITION_ON_PREVIOUS_TEXT,
    )

    segments = []
    raw_parts = []
    for i, seg in enumerate(segments_iter, 1):
        text = seg.text.strip()
        raw_parts.append(text)
        segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": cc.convert(text)})
        if i % 40 == 0:
            print(f"  Đã xử lý {i} đoạn (tới {seg.end:.1f}s / {duration:.1f}s)...")

    infer_sec = time.perf_counter() - t1
    peak_vram = monitor.stop()

    raw_text = "".join(raw_parts)
    trad_text = cc.convert(raw_text)

    result = {
        "model": f"Breeze-ASR-25 ({args.compute_type})",
        "device": "cuda (GTX 1650)",
        "audio_duration_sec": round(duration, 2),
        "load_sec": round(load_sec, 2),
        "inference_sec": round(infer_sec, 2),
        "rtf": round(infer_sec / duration, 4),
        "speed_x": round(duration / infer_sec, 2),
        "peak_vram_mb": peak_vram,
        "segment_count": len(segments),
        "prompt_used": args.prompt,
        "hotwords_used": args.hotwords,
        "opencc_config": OPENCC_CONFIG,
        "text_traditional": trad_text,
        "segments": segments,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    out_path.with_suffix(".txt").write_text(trad_text, encoding="utf-8")

    print(f"Hoàn tất! Thời gian nhận diện: {infer_sec:.2f}s | Tốc độ: {result['speed_x']}x | RTF: {result['rtf']} | Peak VRAM: {peak_vram} MB")


if __name__ == "__main__":
    main()