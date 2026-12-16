"""SQLite persistence for StudyMate lecture history and accumulated domain glossary."""
from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime
import io
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from app.config import ROOT

DEFAULT_DB_PATH = ROOT / "data" / "studymate.db"


def get_db_path(db_path: Path | str | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_override = os.getenv("STUDYMATE_DB_PATH", "").strip()
    if env_override:
        p = Path(env_override)
        return p if p.is_absolute() else (ROOT / p)
    return DEFAULT_DB_PATH


@contextmanager
def _connect(db_path: Path | str | None = None):
    target = get_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    """Create lectures and glossary tables if they do not exist."""
    target = get_db_path(db_path)
    with _connect(target) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS lectures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                file_name TEXT NOT NULL,
                duration_seconds REAL NOT NULL DEFAULT 0,
                language TEXT NOT NULL DEFAULT 'zh',
                asr_json TEXT NOT NULL,
                enhanced_json TEXT,
                slide_pages_json TEXT,
                slide_keywords_json TEXT,
                audio_sha256 TEXT,
                pipeline_signature TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS glossary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                term_zh TEXT NOT NULL UNIQUE,
                term_en TEXT NOT NULL DEFAULT '',
                pinyin TEXT NOT NULL DEFAULT '',
                meaning_vi TEXT NOT NULL DEFAULT '',
                explanation TEXT NOT NULL DEFAULT '',
                example_sentence TEXT NOT NULL DEFAULT '',
                occurrence_count INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );
            """
        )
        # Backward-compatible migration for existing databases
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(lectures)").fetchall()
        }
        if "slide_pages_json" not in existing_cols:
            conn.execute("ALTER TABLE lectures ADD COLUMN slide_pages_json TEXT")
        if "slide_keywords_json" not in existing_cols:
            conn.execute("ALTER TABLE lectures ADD COLUMN slide_keywords_json TEXT")
        if "audio_sha256" not in existing_cols:
            conn.execute("ALTER TABLE lectures ADD COLUMN audio_sha256 TEXT")
        if "pipeline_signature" not in existing_cols:
            conn.execute("ALTER TABLE lectures ADD COLUMN pipeline_signature TEXT")
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_lectures_audio_cache
            ON lectures (audio_sha256, pipeline_signature)
            """
        )
    return target


def save_lecture(
    asr_payload: dict[str, Any],
    title: str | None = None,
    enhanced_payload: dict[str, Any] | None = None,
    slide_pages: list[dict[str, Any]] | None = None,
    slide_keywords: list[str] | None = None,
    audio_sha256: str | None = None,
    pipeline_signature: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Insert a lecture record with Layer 1 (and optional Layer 2 & slide) JSON."""
    init_db(db_path)
    file_name = str(asr_payload.get("file_name") or "lecture.wav").strip()
    final_title = (title or Path(file_name).stem or "Bài giảng StudyMate").strip()

    timing = asr_payload.get("timing") or {}
    duration = float(timing.get("audio_duration_seconds") or asr_payload.get("duration_seconds") or 0.0)

    lang_obj = asr_payload.get("language")
    if isinstance(lang_obj, dict):
        language = str(lang_obj.get("code") or "zh")
    else:
        language = str(lang_obj or "zh")

    now = datetime.now().isoformat(timespec="seconds")
    asr_str = json.dumps(asr_payload, ensure_ascii=False)
    enh_str = json.dumps(enhanced_payload, ensure_ascii=False) if enhanced_payload is not None else None
    slide_pages_str = json.dumps(slide_pages, ensure_ascii=False) if slide_pages is not None else None
    slide_keywords_str = json.dumps(slide_keywords, ensure_ascii=False) if slide_keywords is not None else None

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO lectures (
                title, file_name, duration_seconds, language,
                asr_json, enhanced_json, slide_pages_json, slide_keywords_json,
                audio_sha256, pipeline_signature, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                final_title,
                file_name,
                round(duration, 2),
                language,
                asr_str,
                enh_str,
                slide_pages_str,
                slide_keywords_str,
                audio_sha256,
                pipeline_signature,
                now,
            ),
        )
        return int(cur.lastrowid)


def find_cached_lecture(
    audio_sha256: str,
    pipeline_signature: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return latest cached lecture matching (audio_sha256, pipeline_signature) with non-empty ASR segments."""
    if not audio_sha256 or not pipeline_signature:
        return None
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, asr_json
            FROM lectures
            WHERE audio_sha256 = ? AND pipeline_signature = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (audio_sha256, pipeline_signature),
        ).fetchone()
    if row is None or not row["asr_json"]:
        return None
    try:
        asr_data = json.loads(row["asr_json"])
    except json.JSONDecodeError:
        return None
    if not isinstance(asr_data, dict):
        return None
    segments = asr_data.get("segments")
    if not isinstance(segments, list) or len(segments) == 0:
        return None
    return {
        "id": int(row["id"]),
        "asr": asr_data,
    }


def update_lecture_enhanced(
    lecture_id: int,
    enhanced_payload: dict[str, Any],
    title: str | None = None,
    slide_pages: list[dict[str, Any]] | None = None,
    slide_keywords: list[str] | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Attach Layer 2 & Layer 3 post-processing JSON (and optional slide data) to an existing lecture."""
    init_db(db_path)
    enh_str = json.dumps(enhanced_payload, ensure_ascii=False)
    updates = ["enhanced_json = ?"]
    params: list[Any] = [enh_str]
    if title:
        updates.append("title = ?")
        params.append(title.strip())
    if slide_pages is not None:
        updates.append("slide_pages_json = ?")
        params.append(json.dumps(slide_pages, ensure_ascii=False))
    if slide_keywords is not None:
        updates.append("slide_keywords_json = ?")
        params.append(json.dumps(slide_keywords, ensure_ascii=False))
    params.append(lecture_id)

    with _connect(db_path) as conn:
        cur = conn.execute(
            f"UPDATE lectures SET {', '.join(updates)} WHERE id = ?",
            tuple(params),
        )
        return cur.rowcount > 0


def list_lectures(limit: int = 100, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return lightweight metadata list of saved lectures (newest first)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, title, file_name, duration_seconds, language,
                   (enhanced_json IS NOT NULL) AS has_enhanced,
                   (slide_pages_json IS NOT NULL AND slide_pages_json != '[]') AS has_slides,
                   created_at
            FROM lectures
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "title": r["title"],
            "file_name": r["file_name"],
            "duration_seconds": float(r["duration_seconds"]),
            "language": r["language"],
            "has_enhanced": bool(r["has_enhanced"]),
            "has_slides": bool(r["has_slides"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def get_lecture(lecture_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Fetch a single lecture including full Layer 1, Layer 2, and optional slide JSON payloads."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM lectures WHERE id = ?", (lecture_id,)).fetchone()
    if row is None:
        return None
    asr_data = json.loads(row["asr_json"]) if row["asr_json"] else {}
    enh_data = json.loads(row["enhanced_json"]) if row["enhanced_json"] else None
    slide_pages = json.loads(row["slide_pages_json"]) if row["slide_pages_json"] else []
    slide_keywords = json.loads(row["slide_keywords_json"]) if row["slide_keywords_json"] else []
    return {
        "id": int(row["id"]),
        "title": row["title"],
        "file_name": row["file_name"],
        "duration_seconds": float(row["duration_seconds"]),
        "language": row["language"],
        "created_at": row["created_at"],
        "asr": asr_data,
        "enhanced": enh_data,
        "slide_pages": slide_pages,
        "slide_keywords": slide_keywords,
    }


def delete_lecture(lecture_id: int, db_path: Path | str | None = None) -> bool:
    """Delete a saved lecture by ID; return True if a row was removed."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM lectures WHERE id = ?", (lecture_id,))
        return cur.rowcount > 0


def _find_example_sentence(term: dict[str, Any], segments: list[dict[str, Any]]) -> str:
    """Pick a representative lecture sentence containing the extracted term."""
    candidates = [str(term.get("term_zh") or "").strip()]
    for orig in term.get("term_originals") or []:
        if orig and str(orig).strip() not in candidates:
            candidates.append(str(orig).strip())
    candidates = [c for c in candidates if c]

    for seg in segments:
        text = str(seg.get("text_clean") or seg.get("text_raw") or seg.get("text") or "").strip()
        if not text:
            continue
        if any(c.casefold() in text.casefold() for c in candidates):
            return text
    return ""


def upsert_glossary_terms(
    terms: list[dict[str, Any]],
    segments: list[dict[str, Any]] | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Accumulate extracted terms into SQLite glossary, summing occurrence_count across sessions."""
    init_db(db_path)
    segs = segments or []
    now = datetime.now().isoformat(timespec="seconds")
    upserted = 0

    with _connect(db_path) as conn:
        for term in terms:
            if not isinstance(term, dict):
                continue
            term_zh = str(term.get("term_zh") or "").strip()
            if not term_zh:
                continue
            term_en = str(term.get("term_en") or term.get("en") or "").strip()
            pinyin = str(term.get("pinyin") or "").strip()
            meaning_vi = str(term.get("meaning_vi") or term.get("vi") or "").strip()
            explanation = str(term.get("explanation_vi") or term.get("explanation") or meaning_vi).strip()
            example = str(term.get("example_sentence") or _find_example_sentence(term, segs)).strip()
            count = max(1, int(term.get("occurrence_count") or len(term.get("timestamps") or []) or 1))

            conn.execute(
                """
                INSERT INTO glossary (
                    term_zh, term_en, pinyin, meaning_vi, explanation, example_sentence, occurrence_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(term_zh) DO UPDATE SET
                    term_en = CASE WHEN excluded.term_en != '' THEN excluded.term_en ELSE glossary.term_en END,
                    pinyin = CASE WHEN excluded.pinyin != '' THEN excluded.pinyin ELSE glossary.pinyin END,
                    meaning_vi = CASE WHEN excluded.meaning_vi != '' THEN excluded.meaning_vi ELSE glossary.meaning_vi END,
                    explanation = CASE WHEN excluded.explanation != '' THEN excluded.explanation ELSE glossary.explanation END,
                    example_sentence = CASE WHEN excluded.example_sentence != '' THEN excluded.example_sentence ELSE glossary.example_sentence END,
                    occurrence_count = glossary.occurrence_count + excluded.occurrence_count,
                    updated_at = excluded.updated_at
                """,
                (term_zh, term_en, pinyin, meaning_vi, explanation, example, count, now),
            )
            upserted += 1

    return upserted


def list_glossary(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all accumulated glossary entries ordered by frequency then term."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, term_zh, term_en, pinyin, meaning_vi, explanation, example_sentence, occurrence_count, updated_at
            FROM glossary
            ORDER BY occurrence_count DESC, term_zh ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def export_glossary_csv(db_path: Path | str | None = None) -> str:
    """Serialize accumulated glossary to UTF-8-SIG CSV string for Excel / Anki review."""
    entries = list_glossary(db_path)
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow(
        [
            "term_zh",
            "pinyin",
            "term_en",
            "meaning_vi",
            "explanation",
            "example_sentence",
            "occurrence_count",
            "updated_at",
        ]
    )
    for item in entries:
        writer.writerow(
            [
                item["term_zh"],
                item["pinyin"],
                item["term_en"],
                item["meaning_vi"],
                item["explanation"],
                item["example_sentence"],
                item["occurrence_count"],
                item["updated_at"],
            ]
        )
    return buf.getvalue()
