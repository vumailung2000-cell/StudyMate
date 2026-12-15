import argparse
import json
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np
import torch
from opencc import OpenCC
from qwen_asr import Qwen3ASRModel


class VRAMMonitor:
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


def load_wav_mono_16k(wav_path: str):
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        assert sr == 16000 and wf.getnchannels() == 1, "Cần file WAV 16kHz mono từ Bước 1."
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, sr


def split_at_quiet_points(audio: np.ndarray, sr: int, min_sec=25, target_sec=40, max_sec=50):
    """Cắt âm thanh tại khung 0.1 giây yên tĩnh nhất trong khoảng [min_sec, max_sec]."""
    chunks = []
    n = len(audio)
    pos = 0
    frame_len = int(0.1 * sr)

    while pos < n:
        if n - pos <= max_sec * sr:
            chunks.append((pos / sr, n / sr, audio[pos:n]))
            break

        win_start = pos + min_sec * sr
        win_end = min(n, pos + max_sec * sr)
        window = audio[win_start:win_end]

        num_frames = len(window) // frame_len
        if num_frames > 0:
            frames = window[: num_frames * frame_len].reshape(num_frames, frame_len)
            rms = np.sqrt(np.mean(frames ** 2, axis=1))
            best_idx = int(np.argmin(rms))
            cut = win_start + best_idx * frame_len + frame_len // 2
        else:
            cut = pos + target_sec * sr

        chunks.append((pos / sr, cut / sr, audio[pos:cut]))
        pos = cut

    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", default=r".\benchmark_out\Thu_nghiem_16k.wav")
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--context", default="", help="Tùy chọn: từ khóa ngữ cảnh môn học")
    parser.add_argument("--out", default=r".\benchmark_out\qwen3_06b.json")
    args = parser.parse_args()

    audio, sr = load_wav_mono_16k(args.wav)
    duration = len(audio) / float(sr)
    chunks = split_at_quiet_points(audio, sr)
    print(f"Đã chia file {duration:.1f}s thành {len(chunks)} đoạn tại các điểm nghỉ.")

    cc = OpenCC("s2twp")
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.float32

    monitor = VRAMMonitor()
    monitor.start()

    t0 = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch_dtype,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=512,
    )
    load_sec = time.perf_counter() - t0
    print(f"[Qwen3-ASR-0.6B ({args.dtype})] Nạp mô hình: {load_sec:.2f}s")

    t1 = time.perf_counter()
    segments = []
    raw_parts = []

    for idx, (start_s, end_s, chunk_arr) in enumerate(chunks, 1):
        res = model.transcribe(
            audio=(chunk_arr, sr),
            language="Chinese",
            context=args.context,
        )
        text = res[0].text.strip()
        raw_parts.append(text)
        segments.append({"start": round(start_s, 2), "end": round(end_s, 2), "text": cc.convert(text)})
        print(f"  [{idx}/{len(chunks)}] {start_s:.1f}s - {end_s:.1f}s | {len(text)} ký tự")

    infer_sec = time.perf_counter() - t1
    peak_vram = monitor.stop()

    raw_text = "".join(raw_parts)
    trad_text = cc.convert(raw_text)

    result = {
        "model": f"Qwen3-ASR-0.6B ({args.dtype})",
        "device": "cuda (GTX 1650)",
        "audio_duration_sec": round(duration, 2),
        "load_sec": round(load_sec, 2),
        "inference_sec": round(infer_sec, 2),
        "rtf": round(infer_sec / duration, 4),
        "speed_x": round(duration / infer_sec, 2),
        "peak_vram_mb": peak_vram,
        "segment_count": len(segments),
        "prompt_used": args.context,
        "text_traditional": trad_text,
        "segments": segments,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    out_path.with_suffix(".txt").write_text(trad_text, encoding="utf-8")

    print(f"Hoàn tất! Thời gian nhận diện: {infer_sec:.2f}s | Tốc độ: {result['speed_x']}x | RTF: {result['rtf']} | Peak VRAM: {peak_vram} MB")


if __name__ == "__main__":
    main()