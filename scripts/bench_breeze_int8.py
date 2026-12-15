import argparse
import hashlib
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
    ASR_BEAM_SIZE,
    ASR_COMPUTE_TYPE,
    ASR_CONDITION_ON_PREVIOUS_TEXT,
    ASR_DEVICE,
    ASR_LANGUAGE,
    ASR_TASK,
    ASR_VAD_FILTER,
    DEFAULT_HOTWORDS,
    MODEL_DIR,
    OPENCC_CONFIG,
)

from opencc import OpenCC


def setup_cuda_dlls() -> None:
    """Thêm thư mục DLL của PyTorch vào đường dẫn Windows để CTranslate2 nhận GPU."""
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.exists():
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


class VRAMMonitor:
    """Theo dõi mức sử dụng VRAM nền và đỉnh (MB) qua nvidia-smi mỗi 0.25 giây."""

    def __init__(self, interval_sec: float = 0.25):
        self.interval_sec = interval_sec
        self.baseline_mb = 0
        self.peak_mb = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    @staticmethod
    def read_mb() -> int:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return int(out.strip().splitlines()[0])
        except Exception:
            return 0

    def _poll(self) -> None:
        while not self._stop.is_set():
            val = self.read_mb()
            if val > self.peak_mb:
                self.peak_mb = val
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        current = self.read_mb()
        self.baseline_mb = current
        self.peak_mb = current
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=2)
        return self.peak_mb


def get_wav_duration(wav_path: str) -> float:
    with wave.open(wav_path, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Breeze ASR 25 CTranslate2")
    parser.add_argument("--wav", default=r".\benchmark_out\Thu_nghiem_16k.wav")
    parser.add_argument(
        "--model",
        default=str(MODEL_DIR),
        help="Đường dẫn thư mục model CTranslate2 của Breeze ASR 25 (mặc định từ app.config.MODEL_DIR)",
    )
    parser.add_argument(
        "--device",
        default=ASR_DEVICE,
        choices=["cuda", "cpu"],
        help="Thiết bị chạy suy luận (mặc định từ app.config.ASR_DEVICE)",
    )
    parser.add_argument(
        "--compute-type",
        default=ASR_COMPUTE_TYPE,
        choices=["int8", "float16", "int8_float16", "float32", "int8_float32"],
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=ASR_BEAM_SIZE,
        help="Kích thước beam search (mặc định từ STUDYMATE_ASR_BEAM_SIZE)",
    )
    parser.add_argument(
        "--warmup-wav",
        default="",
        help="File WAV ngắn dùng để warm-up CUDA trong cùng tiến trình trước khi bấm giờ",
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
    parser.add_argument("--out", required=True, help="Đường dẫn file JSON kết quả (bắt buộc chỉ định để tránh ghi đè)")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè nếu file --out đã tồn tại")
    args = parser.parse_args()

    if args.beam_size < 1:
        raise ValueError("--beam-size phải >= 1")

    wav_file = Path(args.wav)
    if not wav_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file WAV: {wav_file}")

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"File kết quả đã tồn tại: {out_path}. Hãy đổi tên --out hoặc truyền --overwrite."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    setup_cuda_dlls()
    from faster_whisper import WhisperModel

    duration = get_wav_duration(str(wav_file))
    wav_sha256 = compute_sha256(wav_file)
    gpu_name = detect_gpu_name() if args.device == "cuda" else "CPU"
    cc = OpenCC(OPENCC_CONFIG)

    monitor = VRAMMonitor(interval_sec=0.25)
    monitor.start()

    t0 = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    load_sec = time.perf_counter() - t0
    print(f"[Breeze-{args.compute_type} | beam={args.beam_size}] Nạp mô hình: {load_sec:.2f}s (VRAM nền: {monitor.baseline_mb} MB)")

    warmup_sec = 0.0
    if args.warmup_wav:
        warmup_file = Path(args.warmup_wav)
        if warmup_file.is_file():
            tw = time.perf_counter()
            w_iter, _ = model.transcribe(
                str(warmup_file),
                language=ASR_LANGUAGE,
                task=ASR_TASK,
                beam_size=args.beam_size,
                vad_filter=ASR_VAD_FILTER,
            )
            for _ in w_iter:
                pass
            warmup_sec = time.perf_counter() - tw
            print(f"  Warm-up GPU hoàn tất trên {warmup_file.name}: {warmup_sec:.2f}s")

    t1 = time.perf_counter()
    segments_iter, info = model.transcribe(
        str(wav_file),
        language=ASR_LANGUAGE,
        task=ASR_TASK,
        beam_size=args.beam_size,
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
        "model": f"Breeze-ASR-25 ({args.compute_type}, beam={args.beam_size})",
        "model_dir": str(Path(args.model).resolve()),
        "device": args.device,
        "gpu_name": gpu_name,
        "compute_type": args.compute_type,
        "beam_size": args.beam_size,
        "language": ASR_LANGUAGE,
        "task": ASR_TASK,
        "vad_filter": ASR_VAD_FILTER,
        "condition_on_previous_text": ASR_CONDITION_ON_PREVIOUS_TEXT,
        "opencc_config": OPENCC_CONFIG,
        "wav_path": str(wav_file),
        "wav_sha256": wav_sha256,
        "audio_duration_sec": round(duration, 2),
        "load_sec": round(load_sec, 2),
        "warmup_wav": str(args.warmup_wav) if args.warmup_wav else None,
        "warmup_sec": round(warmup_sec, 2) if warmup_sec else 0.0,
        "inference_sec": round(infer_sec, 2),
        "rtf": round(infer_sec / duration, 4),
        "speed_x": round(duration / infer_sec, 2),
        "baseline_vram_mb": monitor.baseline_mb,
        "peak_vram_mb": peak_vram,
        "delta_vram_mb": max(0, peak_vram - monitor.baseline_mb),
        "segment_count": len(segments),
        "prompt_used": args.prompt,
        "hotwords_used": args.hotwords,
        "text_raw": raw_text,
        "text_traditional": trad_text,
        "segments": segments,
    }

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    out_path.with_suffix(".txt").write_text(trad_text, encoding="utf-8")

    print(
        f"Hoàn tất! Nhận diện: {infer_sec:.2f}s | Tốc độ: {result['speed_x']}x | "
        f"RTF: {result['rtf']} | VRAM: {monitor.baseline_mb}->{peak_vram} MB"
    )


if __name__ == "__main__":
    main()
