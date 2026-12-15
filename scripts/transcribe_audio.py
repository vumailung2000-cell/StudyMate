
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time

# ==================================================
# 1. Fix CUDA DLL path for Windows
# Must run before importing faster_whisper
# ==================================================

dll_handle = None

try:
    site_packages = Path(sysconfig.get_paths()["purelib"])
    torch_lib = site_packages / "torch" / "lib"

    if torch_lib.exists():
        os.environ["PATH"] = (
            str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        )

        if hasattr(os, "add_dll_directory"):
            dll_handle = os.add_dll_directory(str(torch_lib))

except Exception as exc:
    print("DLL path warning:", exc)


# ==================================================
# 2. Import shared project configuration
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (
    MODEL_DIR,
    DEFAULT_OUTPUT_DIR,
    ASR_DEVICE,
    ASR_COMPUTE_TYPE,
    ASR_LANGUAGE,
    ASR_TASK,
    ASR_BEAM_SIZE,
    ASR_VAD_FILTER,
    ASR_CONDITION_ON_PREVIOUS_TEXT,
    DEFAULT_HOTWORDS,
    OPENCC_CONFIG,
)

# Import GPU-dependent libraries only after the Windows DLL path is configured.
from faster_whisper import WhisperModel
from opencc import OpenCC


# ==================================================
# 4. Helper functions
# ==================================================

def format_srt_time(seconds):
    milliseconds = round(seconds * 1000)

    hours = milliseconds // 3600000
    milliseconds %= 3600000

    minutes = milliseconds // 60000
    milliseconds %= 60000

    secs = milliseconds // 1000
    milliseconds %= 1000

    return (
        f"{hours:02}:{minutes:02}:{secs:02},"
        f"{milliseconds:03}"
    )


def convert_audio(input_path, temp_dir):
    """Convert audio/video to mono 16 kHz WAV."""

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        raise RuntimeError(
            "Không tìm thấy FFmpeg. "
            "Hãy kiểm tra lệnh: ffmpeg -version"
        )

    output_path = temp_dir / "converted_audio.wav"

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_path),
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Không tạo được file WAV sau chuyển đổi.")

    return output_path


def save_srt(segments, output_path, converter):
    """Save Traditional Chinese subtitles with timestamps."""

    lines = []

    for index, segment in enumerate(segments, start=1):
        text = converter.convert(segment.text.strip())

        if not text:
            continue

        lines.extend([
            str(index),
            (
                f"{format_srt_time(segment.start)} --> "
                f"{format_srt_time(segment.end)}"
            ),
            text,
            "",
        ])

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )


# ==================================================
# 5. Main transcription function
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="StudyMate - Breeze ASR 25"
    )

    parser.add_argument(
        "audio",
        type=Path,
        help="Path to input audio or video file",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder for transcription results",
    )

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=ASR_DEVICE,
        help="Processing device",
    )

    args = parser.parse_args()

    input_path = args.audio.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file: {input_path}"
        )

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình: {MODEL_DIR}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== STUDYMATE ASR ==========")
    print("Input:", input_path.name)
    print("Device:", args.device)

    # Convert audio
    print("\nConverting audio to 16 kHz mono WAV...")

    conversion_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as temp_folder:

        temp_dir = Path(temp_folder)
        wav_path = convert_audio(input_path, temp_dir)

        conversion_time = time.perf_counter() - conversion_start

        print(f"Conversion completed: {conversion_time:.2f} seconds")

        # Load model
        compute_type = ASR_COMPUTE_TYPE

        print(
            "\nLoading Breeze ASR 25 "
            f"(device={args.device}, compute_type={compute_type})..."
        )

        load_start = time.perf_counter()

        model = WhisperModel(
            str(MODEL_DIR),
            device=args.device,
            compute_type=compute_type,
        )

        load_time = time.perf_counter() - load_start

        print(f"Model loaded in {load_time:.2f} seconds.")

        # Recognition
        print("\nRecognizing audio...")

        recognition_start = time.perf_counter()

        segments_generator, info = model.transcribe(
            str(wav_path),
            language=ASR_LANGUAGE,
            task=ASR_TASK,
            beam_size=ASR_BEAM_SIZE,
            vad_filter=ASR_VAD_FILTER,
            hotwords=DEFAULT_HOTWORDS or None,
            condition_on_previous_text=ASR_CONDITION_ON_PREVIOUS_TEXT,
        )

        segments = list(segments_generator)

        recognition_time = time.perf_counter() - recognition_start

    # Convert results
    raw_text = "".join(
        segment.text for segment in segments
    ).strip()

    converter = OpenCC(OPENCC_CONFIG)
    traditional_text = converter.convert(raw_text)

    # Output file names
    stem = input_path.stem

    raw_file = output_dir / f"{stem}_raw.txt"
    traditional_file = output_dir / f"{stem}_traditional.txt"
    json_file = output_dir / f"{stem}_segments.json"
    srt_file = output_dir / f"{stem}.srt"

    # Save text
    raw_file.write_text(
        raw_text,
        encoding="utf-8-sig",
    )

    traditional_file.write_text(
        traditional_text,
        encoding="utf-8-sig",
    )

    # Save segment information
    segment_data = []

    for segment in segments:
        segment_data.append({
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": converter.convert(segment.text.strip()),
        })

    result_data = {
        "input_file": input_path.name,
        "model": "Breeze ASR 25",
        "language": info.language,
        "language_probability": info.language_probability,
        "audio_duration": info.duration,
        "conversion_time": round(conversion_time, 3),
        "model_load_time": round(load_time, 3),
        "recognition_time": round(recognition_time, 3),
        "raw_text": raw_text,
        "traditional_text": traditional_text,
        "segments": segment_data,
    }

    json_file.write_text(
        json.dumps(
            result_data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8-sig",
    )

    save_srt(segments, srt_file, converter)

    # Report
    print("\n========== TRANSCRIPTION REPORT ==========")
    print("Detected language:", info.language)
    print("Audio duration:", f"{info.duration:.2f} seconds")
    print("Conversion time:", f"{conversion_time:.2f} seconds")
    print("Model loading time:", f"{load_time:.2f} seconds")
    print("Recognition time:", f"{recognition_time:.2f} seconds")

    print("\n========== TRADITIONAL CHINESE ==========")
    print(traditional_text)

    print("\n========== SAVED FILES ==========")
    print("Raw text:", raw_file)
    print("Traditional text:", traditional_file)
    print("Segments JSON:", json_file)
    print("Subtitles SRT:", srt_file)

    print("\nASR processing completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nERROR:", exc)
        raise
