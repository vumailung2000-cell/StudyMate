from pathlib import Path
from contextlib import asynccontextmanager
from threading import Lock
import hashlib
import os
import sysconfig
import json
import tempfile
import subprocess
import shutil
import time

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, Response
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
from app.database import (
    delete_lecture,
    export_glossary_csv,
    find_cached_lecture,
    get_lecture,
    init_db,
    list_glossary,
    list_lectures,
    save_lecture,
    update_lecture_enhanced,
    upsert_glossary_terms,
)

# Import GPU-dependent libraries only after the Windows DLL path is configured.
from faster_whisper import WhisperModel
from opencc import OpenCC


asr_model = None
asr_lock = Lock()
converter = OpenCC(OPENCC_CONFIG)

ASR_VAD_SPEECH_PAD_MS = 400
ASR_VAD_MAX_SPEECH_DURATION_S = 20


def _get_asr_runtime_config() -> tuple[int, int]:
    """Read runtime ASR beam_size (default 1) and VAD min_silence_duration_ms (default 600)."""
    beam_raw = os.getenv("STUDYMATE_ASR_BEAM_SIZE", "").strip()
    try:
        beam_size = max(1, int(beam_raw)) if beam_raw else 1
    except ValueError:
        beam_size = 1

    vad_raw = os.getenv("STUDYMATE_VAD_MIN_SILENCE_MS", "").strip()
    try:
        min_silence_ms = max(100, int(vad_raw)) if vad_raw else 600
    except ValueError:
        min_silence_ms = 600

    return beam_size, min_silence_ms


def _build_pipeline_signature(beam_size: int, min_silence_ms: int) -> str:
    """Build deterministic ASR-only cache signature."""
    return (
        f"breeze-asr-25|{ASR_COMPUTE_TYPE}|beam={beam_size}"
        f"|vad={min_silence_ms}-{ASR_VAD_SPEECH_PAD_MS}-{ASR_VAD_MAX_SPEECH_DURATION_S}"
        f"|opencc={OPENCC_CONFIG}"
    )


# ==================================================
# 4. Load model only once when API starts
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global asr_model

    init_db()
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
    beam_size, vad_min_silence_ms = _get_asr_runtime_config()

    return {
        "status": "healthy" if asr_model is not None else "loading",
        "model_loaded": asr_model is not None,
        "model": "Breeze ASR 25",
        "device": ASR_DEVICE,
        "compute_type": ASR_COMPUTE_TYPE,
        "language": ASR_LANGUAGE,
        "beam_size": beam_size,
        "vad_filter": ASR_VAD_FILTER,
        "vad_min_silence_ms": vad_min_silence_ms,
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
def transcribe(
    file: UploadFile = File(...),
    force_reprocess: bool = Form(False),
):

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

    try:

        with tempfile.TemporaryDirectory(
            prefix="studymate_"
        ) as temp_folder:

            temp_dir = Path(temp_folder)

            input_path = temp_dir / f"input{suffix}"
            wav_path = temp_dir / "converted_audio.wav"

            # --------------------------------------
            # Save uploaded file temporarily & hash SHA-256 in 1 MB chunks
            # --------------------------------------

            file_size = 0
            hasher = hashlib.sha256()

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

                    hasher.update(chunk)
                    output_file.write(chunk)

            if file_size == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty.",
                )

            audio_sha256 = hasher.hexdigest()
            beam_size, vad_min_silence_ms = _get_asr_runtime_config()
            pipeline_sig = _build_pipeline_signature(beam_size, vad_min_silence_ms)

            if not force_reprocess:
                cached = find_cached_lecture(audio_sha256, pipeline_sig)
                if cached is not None:
                    cached_payload = dict(cached["asr"])
                    cached_payload["lecture_id"] = cached["id"]
                    cached_payload["cache_hit"] = True
                    return cached_payload

            ffmpeg = shutil.which("ffmpeg")

            if not ffmpeg:
                raise HTTPException(
                    status_code=500,
                    detail="FFmpeg is not installed or not in PATH.",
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

            vad_parameters = dict(
                min_silence_duration_ms=vad_min_silence_ms,
                speech_pad_ms=ASR_VAD_SPEECH_PAD_MS,
                max_speech_duration_s=ASR_VAD_MAX_SPEECH_DURATION_S,
            )

            # Prevent simultaneous GPU inference requests
            with asr_lock:

                segments_generator, info = asr_model.transcribe(
                    str(wav_path),
                    language=ASR_LANGUAGE,
                    task=ASR_TASK,
                    beam_size=beam_size,
                    vad_filter=ASR_VAD_FILTER,
                    vad_parameters=vad_parameters,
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
            # Return results to Web App & persist Layer 1
            # --------------------------------------

            response_payload = {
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

                "cache_hit": False,
            }

            try:
                response_payload["lecture_id"] = save_lecture(
                    response_payload,
                    audio_sha256=audio_sha256,
                    pipeline_signature=pipeline_sig,
                )
            except Exception as db_exc:
                print("SQLite save warning:", db_exc)

            return response_payload

    finally:
        file.file.close()


# ==================================================
# 8. StudyMate Phase 2: LLM Post-Processing, History, Glossary, Q&A & Summary
# ==================================================
from typing import Any, Optional
from pydantic import BaseModel
from app.llm_postprocess import (
    GeminiServiceUnavailableError,
    answer_lecture_question,
    enhance_transcript,
    generate_study_summary,
    is_gemini_unavailable_error,
    list_available_glossaries,
    resolve_glossary_path,
)
from app.slide_parser import (
    extract_keywords_from_slides,
    extract_text_from_slide_bytes,
)

SLIDE_ALLOWED_EXTENSIONS = {".pdf", ".pptx"}
GEMINI_503_DETAIL = (
    "Máy chủ Gemini AI đang quá tải tạm thời (503). Vui lòng thử lại sau 10–15 giây."
)


def _norm_kw_set(items: Optional[list[str]]) -> set[str]:
    return {str(x or "").strip().casefold() for x in (items or []) if str(x or "").strip()}


class EnhanceRequest(BaseModel):
    segments: list
    course_name: str = "商業智慧與 Power BI（資料視覺化）"
    extra_keywords: list[str] = []
    slide_keywords: list[str] = []
    slide_pages: Optional[list[dict[str, Any]]] = None
    lecture_id: Optional[int] = None
    file_name: Optional[str] = None
    title: Optional[str] = None
    glossary_id: Optional[str] = "powerbi"
    force_reprocess: bool = False


class AskRequest(BaseModel):
    question: str
    lecture_id: Optional[int] = None
    segments: Optional[list[dict[str, Any]]] = None
    slide_pages: Optional[list[dict[str, Any]]] = None
    terms: Optional[list[dict[str, Any]]] = None
    history: Optional[list[dict[str, str]]] = None
    course_name: str = "商業智慧與 Power BI（資料視覺化）"
    ui_lang: str = "vi"


class SummarizeRequest(BaseModel):
    lecture_id: Optional[int] = None
    segments: Optional[list[dict[str, Any]]] = None
    terms: Optional[list[dict[str, Any]]] = None
    course_name: str = "商業智慧與 Power BI（資料視覺化）"
    ui_lang: str = "vi"


def _resolve_lecture_context(
    lecture_id: Optional[int],
    segments: Optional[list[dict[str, Any]]],
    terms: Optional[list[dict[str, Any]]] = None,
    default_course: str = "商業智慧與 Power BI（資料視覺化）",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    resolved_terms = list(terms or [])
    course_name = default_course

    if segments:
        return segments, resolved_terms, course_name

    if lecture_id is not None:
        record = get_lecture(lecture_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Lecture #{lecture_id} not found.")
        enh = record.get("enhanced") or {}
        asr = record.get("asr") or {}
        segs = enh.get("segments") or asr.get("segments") or []
        if not resolved_terms and isinstance(enh.get("terms"), list):
            resolved_terms = enh["terms"]
        if enh.get("course_name"):
            course_name = str(enh["course_name"])
        if not segs:
            raise HTTPException(status_code=400, detail="Selected lecture has no transcript segments.")
        return segs, resolved_terms, course_name

    raise HTTPException(
        status_code=400,
        detail="Provide either lecture_id or transcript segments.",
    )


@app.post("/slides/parse")
def parse_slides(file: UploadFile = File(...)):
    """Parse an uploaded .pdf or .pptx slide deck into per-page text and domain keywords."""
    original_name = Path(file.filename or "").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SLIDE_ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported slide format. Only .pdf and .pptx are supported.",
        )

    try:
        file_bytes = file.file.read(MAX_FILE_SIZE + 1)
    finally:
        file.file.close()

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded slide file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Slide file exceeds the 200 MB limit.")

    try:
        pages = extract_text_from_slide_bytes(file_bytes, original_name)
        keywords = extract_keywords_from_slides(pages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse slide file: {exc}")

    return {
        "filename": original_name,
        "page_count": len(pages),
        "pages": pages,
        "keywords": keywords,
    }


@app.get("/glossaries")
def get_available_glossaries():
    """List available domain glossary files (data/glossary_*.json) plus 'auto' mode."""
    return {"glossaries": list_available_glossaries()}


@app.post("/enhance")
def enhance_lecture(req: EnhanceRequest):
    gid = (req.glossary_id or "powerbi").strip().lower()
    enhance_kwargs: dict[str, Any] = {
        "segments": req.segments,
        "course_name": req.course_name,
        "extra_keywords": req.extra_keywords,
        "slide_keywords": req.slide_keywords,
    }
    if gid != "powerbi":
        try:
            enhance_kwargs["glossary_path"] = resolve_glossary_path(gid)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except FileNotFoundError as fe:
            raise HTTPException(status_code=404, detail=str(fe))

    # Fast Layer 2 cache hit from SQLite when lecture_id already has matching enhanced data
    if req.lecture_id is not None and not req.force_reprocess:
        try:
            record = get_lecture(req.lecture_id)
        except Exception:
            record = None
        if record and isinstance(record.get("enhanced"), dict):
            saved_enh = record["enhanced"]
            saved_segs = saved_enh.get("segments") or saved_enh.get("ai_segments")
            saved_gid = str(saved_enh.get("glossary_id") or "powerbi").strip().lower()
            if (
                isinstance(saved_segs, list)
                and len(saved_segs) > 0
                and saved_gid == gid
                and _norm_kw_set(req.extra_keywords) == _norm_kw_set(saved_enh.get("extra_keywords"))
                and _norm_kw_set(req.slide_keywords) == _norm_kw_set(record.get("slide_keywords"))
            ):
                cached_resp = dict(saved_enh)
                cached_resp["lecture_id"] = req.lecture_id
                cached_resp["cache_hit"] = True
                return cached_resp

    try:
        enhanced = enhance_transcript(**enhance_kwargs)
    except GeminiServiceUnavailableError:
        raise HTTPException(status_code=503, detail=GEMINI_503_DETAIL)
    except Exception as e:
        if is_gemini_unavailable_error(e):
            raise HTTPException(status_code=503, detail=GEMINI_503_DETAIL)
        raise HTTPException(status_code=500, detail=str(e))

    enhanced["glossary_id"] = gid
    enhanced["extra_keywords"] = list(req.extra_keywords or [])
    enhanced["cache_hit"] = False

    try:
        upsert_glossary_terms(
            enhanced.get("terms") or [],
            enhanced.get("segments") or req.segments,
        )
        saved_id = None
        slide_kws = req.slide_keywords if req.slide_keywords else None
        if req.lecture_id is not None and update_lecture_enhanced(
            req.lecture_id,
            enhanced,
            title=req.title,
            slide_pages=req.slide_pages,
            slide_keywords=slide_kws,
        ):
            saved_id = req.lecture_id
        else:
            stub_asr = {
                "file_name": req.file_name or "lecture.wav",
                "segments": req.segments,
                "timing": {
                    "audio_duration_seconds": round(float(req.segments[-1].get("end") or 0.0), 2)
                    if req.segments
                    else 0.0
                },
            }
            saved_id = save_lecture(
                stub_asr,
                title=req.title,
                enhanced_payload=enhanced,
                slide_pages=req.slide_pages,
                slide_keywords=slide_kws,
            )
        enhanced["lecture_id"] = saved_id
    except Exception as db_exc:
        print("SQLite enhance persist warning:", db_exc)

    return enhanced


@app.get("/lectures")
def get_lectures_list():
    return {"lectures": list_lectures()}


@app.get("/lectures/{lecture_id}")
def get_lecture_detail(lecture_id: int):
    record = get_lecture(lecture_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Lecture #{lecture_id} not found.")
    return record


@app.delete("/lectures/{lecture_id}")
def remove_lecture(lecture_id: int):
    if not delete_lecture(lecture_id):
        raise HTTPException(status_code=404, detail=f"Lecture #{lecture_id} not found.")
    return {"deleted": True, "id": lecture_id}


@app.get("/glossary")
def get_accumulated_glossary():
    return {"terms": list_glossary()}


@app.get("/glossary/export.csv")
def download_glossary_csv():
    csv_text = export_glossary_csv()
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="studymate_glossary.csv"'},
    )


@app.post("/ask")
def ask_lecture(req: AskRequest):
    if not (req.question or "").strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    segs, resolved_terms, course = _resolve_lecture_context(
        req.lecture_id,
        req.segments,
        terms=req.terms,
        default_course=req.course_name,
    )
    resolved_slides = req.slide_pages
    if not resolved_slides and req.lecture_id is not None:
        record = get_lecture(req.lecture_id)
        if record:
            resolved_slides = record.get("slide_pages") or None
    ask_kwargs: dict[str, Any] = {
        "segments": segs,
        "question": req.question,
        "course_name": course,
        "ui_lang": req.ui_lang,
        "slide_pages": resolved_slides,
    }
    if req.history:
        ask_kwargs["history"] = req.history
    if resolved_terms:
        ask_kwargs["terms"] = resolved_terms
    try:
        return answer_lecture_question(**ask_kwargs)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except GeminiServiceUnavailableError:
        raise HTTPException(status_code=503, detail=GEMINI_503_DETAIL)
    except Exception as e:
        if is_gemini_unavailable_error(e):
            raise HTTPException(status_code=503, detail=GEMINI_503_DETAIL)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summarize")
def summarize_lecture(req: SummarizeRequest):
    segs, terms, course = _resolve_lecture_context(
        req.lecture_id,
        req.segments,
        terms=req.terms,
        default_course=req.course_name,
    )
    try:
        return generate_study_summary(
            segments=segs,
            terms=terms,
            course_name=course,
            ui_lang=req.ui_lang,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except GeminiServiceUnavailableError:
        raise HTTPException(status_code=503, detail=GEMINI_503_DETAIL)
    except Exception as e:
        if is_gemini_unavailable_error(e):
            raise HTTPException(status_code=503, detail=GEMINI_503_DETAIL)
        raise HTTPException(status_code=500, detail=str(e))