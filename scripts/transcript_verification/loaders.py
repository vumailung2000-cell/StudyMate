"""Flexible transcript and glossary loaders with strict timestamp & encoding validation."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any


@dataclass
class Segment:
    index: int
    text: str
    start: float | None = None
    end: float | None = None
    timestamp_status: str = "none"  # exact | estimated | invalid | none
    text_raw: str | None = None
    text_clean: str | None = None
    alignment_confidence: float | None = None


@dataclass
class TranscriptSource:
    source_key: str  # notebooklm | breeze | paraformer
    display_name: str
    path: str | None
    sha256: str | None
    has_timestamps: bool
    full_text: str
    segments: list[Segment] = field(default_factory=list)
    audio_duration_sec: float | None = None
    warnings: list[str] = field(default_factory=list)
    encoding_error: bool = False


@dataclass
class GlossaryEntry:
    zh: str
    en: str
    vi: str
    pinyin: str = ""
    aliases: list[str] = field(default_factory=list)


def compute_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_text_safely(path: Path) -> tuple[str, list[str], bool]:
    """Read UTF-8/UTF-8-SIG text; on invalid UTF-8 bytes, decode with replacement and record a warning."""
    raw_bytes = path.read_bytes()
    try:
        return raw_bytes.decode("utf-8-sig"), [], False
    except UnicodeDecodeError as exc:
        warning = f"UTF-8 decoding error in {path.name} (pos {exc.start}): decoded with replacement characters."
        return raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff"), [warning], True


def validate_timestamp_pair(start: Any, end: Any) -> tuple[float | None, float | None, str]:
    """Validate start/end timestamps. Never fabricate timestamps."""
    if start is None and end is None:
        return None, None, "none"
    try:
        s_val = float(start)
        e_val = float(end)
    except (TypeError, ValueError):
        return None, None, "invalid"

    if not (math.isfinite(s_val) and math.isfinite(e_val)):
        return None, None, "invalid"
    if s_val < 0 or e_val < 0 or e_val < s_val:
        return None, None, "invalid"
    return round(s_val, 3), round(e_val, 3), "exact"


def _extract_segment_text(seg: dict[str, Any]) -> tuple[str, str | None, str | None]:
    text_raw = seg.get("text_raw")
    text_clean = seg.get("text_clean")
    text = seg.get("text")

    # Prefer raw/original ASR text for verification so we never hide original recognition errors.
    primary = ""
    for candidate in (text, text_raw, text_clean):
        if isinstance(candidate, str) and candidate.strip():
            primary = candidate.strip()
            break
    return (
        primary,
        text_raw.strip() if isinstance(text_raw, str) else None,
        text_clean.strip() if isinstance(text_clean, str) else None,
    )


def _extract_json_full_text(data: dict[str, Any], segments: list[Segment]) -> str:
    for key in ("text_traditional", "traditional_text", "layer1_raw_text", "raw_text", "text"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    transcript_obj = data.get("transcript")
    if isinstance(transcript_obj, dict):
        for key in ("traditional_chinese", "raw"):
            val = transcript_obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return "".join(seg.text for seg in segments).strip()


def _extract_duration(data: dict[str, Any]) -> float | None:
    for key in ("audio_duration_sec", "audio_duration", "duration"):
        val = data.get(key)
        if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
            return round(float(val), 2)
    timing = data.get("timing")
    if isinstance(timing, dict):
        val = timing.get("audio_duration_seconds")
        if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
            return round(float(val), 2)
    return None


def load_transcript_source(
    path: Path | str,
    source_key: str,
    display_name: str,
) -> TranscriptSource:
    """Load TXT or JSON transcript source across NotebookLM, Breeze, and Paraformer formats."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Transcript file not found: {file_path}")

    sha256 = compute_sha256(file_path)
    text_content, warnings, encoding_error = read_text_safely(file_path)

    if file_path.suffix.lower() == ".json":
        try:
            payload = json.loads(text_content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {file_path}: {exc}") from exc

        # Support wrapped StudyMate_full.json structure {"asr": {...}, "enhanced": {...}}
        if isinstance(payload, dict) and "asr" in payload and "segments" not in payload:
            asr_block = payload.get("asr")
            if isinstance(asr_block, dict):
                payload = asr_block
                warnings.append("Extracted nested 'asr' block from combined JSON payload.")

        raw_segments: list[Any] = []
        if isinstance(payload, list):
            raw_segments = payload
            payload_dict: dict[str, Any] = {}
        elif isinstance(payload, dict):
            payload_dict = payload
            candidate_segs = payload.get("segments")
            if isinstance(candidate_segs, list):
                raw_segments = candidate_segs
        else:
            raise ValueError(f"Unsupported JSON root type in {file_path}: {type(payload).__name__}")

        segments: list[Segment] = []
        valid_ts_count = 0
        invalid_ts_count = 0

        for idx, item in enumerate(raw_segments):
            if not isinstance(item, dict):
                continue
            primary, text_raw, text_clean = _extract_segment_text(item)
            if not primary:
                continue
            start, end, ts_status = validate_timestamp_pair(item.get("start"), item.get("end"))
            if ts_status == "exact":
                valid_ts_count += 1
            elif ts_status == "invalid":
                invalid_ts_count += 1
            segments.append(
                Segment(
                    index=idx,
                    text=primary,
                    start=start,
                    end=end,
                    timestamp_status=ts_status,
                    text_raw=text_raw,
                    text_clean=text_clean,
                )
            )

        if invalid_ts_count:
            warnings.append(
                f"Discarded {invalid_ts_count} invalid timestamp(s) in {file_path.name}; never fabricated."
            )

        full_text = _extract_json_full_text(payload_dict, segments)
        return TranscriptSource(
            source_key=source_key,
            display_name=display_name,
            path=str(file_path),
            sha256=sha256,
            has_timestamps=valid_ts_count > 0,
            full_text=full_text,
            segments=segments,
            audio_duration_sec=_extract_duration(payload_dict),
            warnings=warnings,
            encoding_error=encoding_error,
        )

    # Plain TXT source (no timestamps)
    cleaned = text_content.strip()
    return TranscriptSource(
        source_key=source_key,
        display_name=display_name,
        path=str(file_path),
        sha256=sha256,
        has_timestamps=False,
        full_text=cleaned,
        segments=[],
        audio_duration_sec=None,
        warnings=warnings,
        encoding_error=encoding_error,
    )


def load_glossary(path: Path | str | None) -> tuple[str, list[GlossaryEntry], str | None]:
    """Load course glossary JSON without modifying it."""
    if path is None:
        return "", [], None
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Glossary file not found: {file_path}")

    sha256 = compute_sha256(file_path)
    content, _, _ = read_text_safely(file_path)
    data = json.loads(content)
    course_name = str(data.get("course_name", "")).strip()
    entries: list[GlossaryEntry] = []
    for item in data.get("terms", []):
        if not isinstance(item, dict) or not item.get("zh"):
            continue
        aliases_raw = item.get("aliases") or []
        aliases = [str(a).strip() for a in aliases_raw if isinstance(a, str) and a.strip()]
        entries.append(
            GlossaryEntry(
                zh=str(item.get("zh", "")).strip(),
                en=str(item.get("en", "")).strip(),
                vi=str(item.get("vi", "")).strip(),
                pinyin=str(item.get("pinyin", "")).strip(),
                aliases=aliases,
            )
        )
    return course_name, entries, sha256
