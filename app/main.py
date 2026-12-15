from pathlib import Path
from contextlib import asynccontextmanager
from threading import Lock
import os
import sysconfig
import json
import tempfile
import subprocess
import shutil
import time

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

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
    print("CUDA DLL warning:", exc)


# ==================================================
# 2. Import shared project configuration
# ==================================================

from app.config import (
    ROOT,
    MODEL_DIR,
    MAX_FILE_SIZE,
    ALLOWED_EXTENSIONS,
    DEFAULT_HOTWORDS,
    ASR_DEVICE,
    ASR_COMPUTE_TYPE,
    ASR_LANGUAGE,
    ASR_TASK,
    ASR_BEAM_SIZE,
    ASR_VAD_FILTER,
    ASR_CONDITION_ON_PREVIOUS_TEXT,
    OPENCC_CONFIG,
)

# Import GPU-dependent libraries only after the Windows DLL path is configured.
from faster_whisper import WhisperModel
from opencc import OpenCC


asr_model = None
asr_lock = Lock()
converter = OpenCC(OPENCC_CONFIG)


# ==================================================
# 4. Load model only once when API starts
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global asr_model

    print(
        f"\nLoading Breeze ASR 25 "
        f"(device={ASR_DEVICE}, compute_type={ASR_COMPUTE_TYPE})..."
    )

    if not MODEL_DIR.exists():
        raise RuntimeError(
            f"Model folder not found: {MODEL_DIR}"
        )

    asr_model = WhisperModel(
        str(MODEL_DIR),
        device=ASR_DEVICE,
        compute_type=ASR_COMPUTE_TYPE,
    )

    print("Breeze ASR 25 is ready.")

    yield

    asr_model = None
    print("ASR service stopped.")


app = FastAPI(
    title="StudyMate ASR API",
    description="Speech recognition service for StudyMate.",
    version="0.1.0",
    lifespan=lifespan,
)


# ==================================================
# StudyMate Web Interface
# ==================================================

STATIC_DIR = ROOT / "app" / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _serve_study_interface() -> FileResponse:
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        raise HTTPException(
            status_code=404,
            detail="StudyMate interface not found.",
        )
    return FileResponse(html_file)


@app.get("/", include_in_schema=False)
def home():
    return _serve_study_interface()


@app.get("/ui", include_in_schema=False)
def user_interface():
    return _serve_study_interface()


# ==================================================
# 5. Helper: convert seconds to SRT timestamp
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


# ==================================================
# 6. Health check
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "healthy" if asr_model is not None else "loading",
        "model_loaded": asr_model is not None,
        "model": "Breeze ASR 25",
        "device": ASR_DEVICE,
        "compute_type": ASR_COMPUTE_TYPE,
        "language": ASR_LANGUAGE,
        "beam_size": ASR_BEAM_SIZE,
        "vad_filter": ASR_VAD_FILTER,
        "opencc_config": OPENCC_CONFIG,
    }


@app.get("/demo-sample")
def demo_sample():
    """Return the prepared Power BI demo data for the StudyMate interface."""
    demo_file = ROOT / "data" / "demo_sample.json"

    if not demo_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Power BI demo sample data was not found.",
        )

    try:
        with demo_file.open("r", encoding="utf-8-sig") as input_file:
            return json.load(input_file)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Power BI demo sample contains invalid JSON: {exc}",
        )
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read Power BI demo sample: {exc}",
        )


# ==================================================
# 7. Upload and transcribe audio/video
# ==================================================

@app.post("/transcribe")
def transcribe(file: UploadFile = File(...)):

    if asr_model is None:
        raise HTTPException(
            status_code=503,
            detail="ASR model is not ready.",
        )

    original_name = Path(file.filename or "upload").name
    suffix = Path(original_name).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format.",
        )

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        raise HTTPException(
            status_code=500,
            detail="FFmpeg is not installed or not in PATH.",
        )

    try:

        with tempfile.TemporaryDirectory(
            prefix="studymate_"
        ) as temp_folder:

            temp_dir = Path(temp_folder)

            input_path = temp_dir / f"input{suffix}"
            wav_path = temp_dir / "converted_audio.wav"

            # --------------------------------------
            # Save uploaded file temporarily
            # --------------------------------------

            file_size = 0

            with input_path.open("wb") as output_file:

                while True:

                    chunk = file.file.read(1024 * 1024)

                    if not chunk:
                        break

                    file_size += len(chunk)

                    if file_size > MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="File exceeds the 200 MB limit.",
                        )

                    output_file.write(chunk)

            if file_size == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty.",
                )

            # --------------------------------------
            # Convert to mono 16 kHz WAV
            # --------------------------------------

            print(f"\nProcessing: {original_name}")

            conversion_start = time.perf_counter()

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
                str(wav_path),
            ]

            try:
                subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                )

            except subprocess.CalledProcessError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Audio conversion failed: "
                        + (exc.stderr or "Unknown FFmpeg error")[-1000:]
                    ),
                )

            conversion_time = (
                time.perf_counter() - conversion_start
            )

            # --------------------------------------
            # Run Breeze ASR
            # --------------------------------------

            recognition_start = time.perf_counter()

            # Prevent simultaneous GPU inference requests
            with asr_lock:

                segments_generator, info = asr_model.transcribe(
                    str(wav_path),
                    language=ASR_LANGUAGE,
                    task=ASR_TASK,
                    beam_size=ASR_BEAM_SIZE,
                    vad_filter=ASR_VAD_FILTER,
                    hotwords=DEFAULT_HOTWORDS or None,
                    condition_on_previous_text=ASR_CONDITION_ON_PREVIOUS_TEXT,
                )

                segments = list(segments_generator)

            recognition_time = (
                time.perf_counter() - recognition_start
            )

            # --------------------------------------
            # Build Traditional Chinese transcript
            # --------------------------------------

            raw_text = "".join(
                segment.text for segment in segments
            ).strip()

            traditional_text = converter.convert(raw_text)

            # --------------------------------------
            # Build structured segments and SRT
            # --------------------------------------

            segment_data = []
            srt_lines = []

            for index, segment in enumerate(segments, start=1):

                segment_text = converter.convert(
                    segment.text.strip()
                )

                if not segment_text:
                    continue

                segment_data.append({
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "text": segment_text,
                })

                srt_lines.extend([
                    str(index),
                    (
                        f"{format_srt_time(segment.start)} --> "
                        f"{format_srt_time(segment.end)}"
                    ),
                    segment_text,
                    "",
                ])

            subtitles_srt = "\n".join(srt_lines)

            # --------------------------------------
            # Return results to Web App
            # --------------------------------------

            return {
                "status": "success",
                "file_name": original_name,
                "model": "Breeze ASR 25",

                "language": {
                    "code": info.language,
                    "probability": info.language_probability,
                },

                "timing": {
                    "audio_duration_seconds": round(
                        info.duration, 2
                    ),
                    "conversion_seconds": round(
                        conversion_time, 2
                    ),
                    "recognition_seconds": round(
                        recognition_time, 2
                    ),
                },

                "transcript": {
                    "raw": raw_text,
                    "traditional_chinese": traditional_text,
                },

                "segments": segment_data,

                "subtitles_srt": subtitles_srt,
            }

    finally:
        file.file.close()

# --- StudyMate LLM Post-Processing Endpoint ---
from pydantic import BaseModel
from app.llm_postprocess import enhance_transcript

class EnhanceRequest(BaseModel):
    segments: list
    course_name: str = "商業智慧與 Power BI（資料視覺化）"
    extra_keywords: list[str] = []

@app.post("/enhance")
def enhance_lecture(req: EnhanceRequest):
    try:
        return enhance_transcript(
            segments=req.segments,
            course_name=req.course_name,
            extra_keywords=req.extra_keywords,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))