"""Shared configuration for StudyMate ASR.

The defaults match the current Breeze INT8 benchmark configuration.
Values can be overridden through environment variables or the project .env file.
"""
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable safely."""
    value = os.getenv(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    raise ValueError(
        f"Invalid boolean value for {name}: {value!r}. "
        "Use true/false, yes/no, on/off, or 1/0."
    )


def _env_path(name: str, default: Path) -> Path:
    """Resolve a path from the environment, relative to the project root."""
    value = os.getenv(name, "").strip()
    if not value:
        return default.resolve()

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


# Project paths
MODEL_DIR = _env_path(
    "STUDYMATE_ASR_MODEL_DIR",
    ROOT / "models" / "breeze-asr-25-ct2" / "int8_float16",
)
DEFAULT_OUTPUT_DIR = ROOT / "results"

# ASR settings shared by the API, command-line transcription, and benchmark.
ASR_DEVICE = os.getenv("STUDYMATE_ASR_DEVICE", "cuda").strip().lower()
ASR_COMPUTE_TYPE = os.getenv("STUDYMATE_ASR_COMPUTE_TYPE", "int8").strip()
ASR_LANGUAGE = os.getenv("STUDYMATE_ASR_LANGUAGE", "zh").strip()
ASR_TASK = os.getenv("STUDYMATE_ASR_TASK", "transcribe").strip()
ASR_BEAM_SIZE = int(os.getenv("STUDYMATE_ASR_BEAM_SIZE", "5"))
ASR_VAD_FILTER = _env_bool("STUDYMATE_ASR_VAD_FILTER", True)
ASR_CONDITION_ON_PREVIOUS_TEXT = _env_bool(
    "STUDYMATE_ASR_CONDITION_ON_PREVIOUS_TEXT",
    False,
)

DEFAULT_HOTWORDS = os.getenv(
    "STUDYMATE_ASR_HOTWORDS",
    (
        "Power BI Excel Dashboard 資料表 關聯 直條圖 橫條圖 折線圖 "
        "圓形圖 樹狀圖 圖例 加總 量值 篩選器 儀表板 視覺化 銷售總額"
    ),
).strip()

# Taiwan Traditional Chinese conversion, including Taiwan vocabulary variants.
OPENCC_CONFIG = os.getenv("STUDYMATE_OPENCC_CONFIG", "s2twp").strip()

# Upload limits
MAX_FILE_SIZE = int(
    os.getenv("STUDYMATE_MAX_FILE_SIZE", str(200 * 1024 * 1024))
)
ALLOWED_EXTENSIONS = frozenset({
    ".mp3",
    ".wav",
    ".m4a",
    ".mp4",
    ".webm",
    ".flac",
    ".ogg",
    ".aac",
})

if ASR_BEAM_SIZE < 1:
    raise ValueError("STUDYMATE_ASR_BEAM_SIZE must be at least 1.")

if MAX_FILE_SIZE < 1:
    raise ValueError("STUDYMATE_MAX_FILE_SIZE must be greater than 0.")
