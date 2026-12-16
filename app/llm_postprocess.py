import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


_GLOSSARY_ID_RE = re.compile(r"^[a-z0-9_-]+$")
AUTO_GLOSSARY_PATH = Path("__studymate_auto_glossary__")


def load_glossary(glossary_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(glossary_path) if glossary_path is not None else (ROOT / "data" / "glossary_powerbi.json")
    if not path.exists():
        return {"course_name": "資訊管理專業課程", "terms": []}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def list_available_glossaries(data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Scan data/glossary_*.json and append the 'auto' slide/custom-keyword option."""
    target_dir = Path(data_dir) if data_dir is not None else (ROOT / "data")
    items: List[Dict[str, Any]] = []
    if target_dir.is_dir():
        for file_path in sorted(target_dir.glob("glossary_*.json")):
            gid = file_path.stem.removeprefix("glossary_").strip().lower()
            if not gid or not _GLOSSARY_ID_RE.match(gid):
                continue
            try:
                payload = json.loads(file_path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                continue
            course_name = str(payload.get("course_name") or gid).strip()
            terms = payload.get("terms") or []
            items.append(
                {
                    "id": gid,
                    "course_name": course_name,
                    "term_count": len(terms) if isinstance(terms, list) else 0,
                }
            )
    items.sort(key=lambda item: (0 if item["id"] == "powerbi" else 1, item["id"]))
    items.append(
        {
            "id": "auto",
            "course_name": "自動偵測（僅使用投影片／自訂關鍵字）",
            "term_count": 0,
        }
    )
    return items


def resolve_glossary_path(
    glossary_id: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Map a glossary_id (e.g. 'powerbi', 'database', 'auto') to its glossary JSON path."""
    if glossary_id is None or not str(glossary_id).strip():
        return None
    gid = str(glossary_id).strip().lower()
    if gid == "auto":
        return AUTO_GLOSSARY_PATH
    if not _GLOSSARY_ID_RE.match(gid):
        raise ValueError(f"Invalid glossary_id: '{glossary_id}'")
    target_dir = Path(data_dir) if data_dir is not None else (ROOT / "data")
    path = target_dir / f"glossary_{gid}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Glossary '{gid}' not found.")
    return path


def build_prompt(
    batch_segments: List[Dict[str, Any]],
    course_name: str,
    glossary_terms: List[Dict[str, str]],
) -> str:
    term_lines_list = []
    for t in glossary_terms[:100]:
        zh = str(t.get("zh") or "").strip()
        if not zh:
            continue
        details = [f"標準術語：{zh}"]
        if t.get("pinyin"): details.append(f"拼音：{str(t['pinyin']).strip()}")
        if t.get("en"): details.append(f"英文：{str(t['en']).strip()}")
        if t.get("vi"): details.append(f"越南語：{str(t['vi']).strip()}")
        aliases = t.get("aliases") or []
        if not isinstance(aliases, list): aliases = [aliases]
        alias_text = "、".join(str(x).strip() for x in aliases if str(x).strip())
        if alias_text:
            details.append(f"別名／常見辨識：{alias_text}")
        term_lines_list.append("- " + "；".join(details))

    term_lines = "\n".join(term_lines_list) or "目前沒有術語參考表"
    term_lines += (
        "\n別名規則：ASR文字出現別名時，若語境確認是同一概念，請使用標準術語，並在corrections中記錄原文與修正後文字；若無法確認，保留原文。"
        "\n術語輸出規則：term_original必須保留ASR原始詞形；term_zh使用標準術語。"
    )

    seg_lines = "\n".join(
        f"[{s['id']}] ({s['start']}s-{s['end']}s) {s['text']}"
        for s in batch_segments
    )

    return f"""你是台灣大學資訊管理系「StudyMate」課程逐字稿校對與術語助教。
課程主題：{course_name}

以下是本課程常見專業術語參考表（僅在語音同音誤辨且語境合理時才修正，嚴禁憑空插入未說過的詞彙）：
{term_lines}

請針對下方語音辨識（ASR）分段內容執行三項任務：
1. **嚴謹校對與加標點（Layer 2）**：
   - 保留原意與口語結構，**不可改寫或摘要講者原話**。
   - 補上台灣繁體中文標點符號（，。、？！）。
   - 修正明顯同音字或中英混用誤辨（例如：紙條圖→直條圖、圖利→圖例、家種→加總、mouse 函式→MONTH 函式、G 或是越→季或是月、走的區塊→軸的區塊、數值單位設為 5→設為無、每關應用→美觀易用、資料資料→資料）。
   - 統一台灣用語（如「儀錶板」統一為「儀表板」，原本的「項目」若被誤轉為「專案」且語境指清單項目，請還原為「項目」）。
2. **記錄每一筆修正（Corrections）**：只記錄文字實質修改（不含單純加標點），說明修改原因。
3. **提取專業術語（Layer 3）**：找出本段中對國際學生重要的專業術語，提供繁體中文、漢語拼音、對應英文、簡短越南語詞義，以及貼合本段語境的越南語白話解釋（1–2句）。

請嚴格輸出合法 JSON，結構如下：
{{
  "segments": [
    {{"id": 0, "text_clean": "修正並加標點後的繁體中文"}}
  ],
  "corrections": [
    {{"segment_id": 0, "original": "紙條圖", "corrected": "直條圖", "reason": "同音誤辨"}}
  ],
  "terms": [
    {{
      "term_original": "合併欄位", "term_zh": "合併儲存格",
      "pinyin": "hé bìng chǔ cún gé",
      "term_en": "Merged Cells",
      "meaning_vi": "Ô được gộp",
      "explanation_vi": "Nhiều ô liền kề trong Excel được gộp thành một ô; cần bỏ gộp ô trước khi đưa bảng vào Power BI.",
      "segment_ids": [0]
    }}
  ]
}}

以下是待處理的 ASR 分段：
{seg_lines}
"""


_GEMINI_HTTP_TIMEOUT_MS = 25_000
_MODEL_COOLDOWN_429_SEC = 300.0
_MODEL_COOLDOWN_503_SEC = 120.0
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}


def _strip_markdown_fence(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_gemini_json(raw_text: str) -> Dict[str, Any]:
    """Parse Gemini JSON safely; recover clean answer text if quotes/newlines/truncation break syntax."""
    text = _strip_markdown_fence(raw_text)
    if not text:
        return {"answer": ""}

    for candidate in (text,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        try:
            parsed = json.loads(candidate, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        sliced = re.sub(r",\s*([}\]])", r"\1", text[start : end + 1])
        try:
            parsed = json.loads(sliced, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback recovery for truncated or unescaped-quote JSON responses
    recovered: Dict[str, Any] = {"_recovered_from_malformed_json": True}
    ans_match = re.search(
        r'"answer"\s*:\s*"(.*?)(?:"\s*,\s*"(?:citations|suggested_questions)"|"\s*}\s*$|$)',
        text,
        flags=re.DOTALL,
    )
    if ans_match:
        ans_raw = ans_match.group(1)
        ans_clean = (
            ans_raw.replace('\\"', '"')
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\")
            .strip()
        )
        recovered["answer"] = ans_clean
    else:
        recovered["answer"] = text

    cit_matches = re.findall(
        r'\{\s*"timestamp"\s*:\s*"([^"]+)"\s*,\s*"quote"\s*:\s*"([^"]*)"\s*\}',
        text,
        flags=re.DOTALL,
    )
    if cit_matches:
        recovered["citations"] = [
            {"timestamp": ts.strip(), "quote": q.strip()} for ts, q in cit_matches
        ]

    sq_match = re.search(r'"suggested_questions"\s*:\s*\[(.*?)\]', text, flags=re.DOTALL)
    if sq_match:
        sq_items = re.findall(r'"((?:[^"\\]|\\.)+)"', sq_match.group(1))
        if sq_items:
            recovered["suggested_questions"] = [
                s.replace('\\"', '"').strip() for s in sq_items if s.strip()
            ]

    return recovered


def call_gemini_json(client: genai.Client, model_name: str, prompt: str, retries: int = 2) -> Dict[str, Any]:
    # Prefer stable Flash models immediately after primary model so 429/503/504 fails over in <1s
    fallback_chain = []
    for m in [
        model_name,
        "gemini-2.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
    ]:
        if m and m not in fallback_chain:
            fallback_chain.append(m)

    now = time.monotonic()
    candidates = [m for m in fallback_chain if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now] or fallback_chain

    last_err = None
    for m in candidates:
        for attempt in range(1, retries + 1):
            try:
                response = client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                if m != model_name:
                    print(f"  [Du phong] Da xu ly thanh cong bang {m}")
                return _parse_gemini_json(response.text or "")
            except Exception as e:
                last_err = e
                msg = str(e)
                msg_low = msg.lower()
                print(f"  [Canh bao] {m} (lan {attempt}/{retries}) loi: {msg[:120]}")
                if any(tok in msg_low for tok in ("429", "resource_exhausted", "limit: 0", "quota")):
                    _MODEL_COOLDOWN_UNTIL[m] = time.monotonic() + _MODEL_COOLDOWN_429_SEC
                    break
                if any(
                    tok in msg_low
                    for tok in (
                        "503",
                        "504",
                        "unavailable",
                        "404",
                        "not_found",
                        "timeout",
                        "timed out",
                        "deadline_exceeded",
                    )
                ):
                    _MODEL_COOLDOWN_UNTIL[m] = time.monotonic() + _MODEL_COOLDOWN_503_SEC
                    break
                if attempt < retries:
                    time.sleep(0.8 * attempt)
    raise last_err



def build_glossary_index(
    glossary_terms: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """Map canonical terms and aliases to their glossary entries."""
    index: Dict[str, Dict[str, Any]] = {}

    for entry in glossary_terms:
        if not isinstance(entry, dict):
            continue

        canonical = str(entry.get("zh") or "").strip()
        if not canonical:
            continue

        aliases = entry.get("aliases") or []
        if not isinstance(aliases, list):
            aliases = [aliases]

        for label in [canonical] + aliases:
            normalized = str(label).strip().casefold()
            if normalized:
                index[normalized] = entry

    return index


def _format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def add_extracted_term(
    term: Dict[str, Any],
    glossary_index: Dict[str, Dict[str, Any]],
    indexed_segments: List[Dict[str, Any]],
    term_registry: Dict[str, Dict[str, Any]],
    clean_map: Optional[Dict[int, str]] = None,
) -> bool:
    """Validate an extracted term against transcript text, normalize via glossary, and merge duplicates."""
    if not isinstance(term, dict):
        return False

    candidate = str(term.get("term_zh") or "").strip()
    source_label = str(term.get("term_original") or candidate).strip()
    if not candidate and not source_label:
        return False

    matched = (
        glossary_index.get(candidate.casefold())
        or glossary_index.get(source_label.casefold())
    )

    canonical_zh = str((matched or {}).get("zh") or candidate or source_label).strip()
    if not canonical_zh:
        return False

    reg_key = canonical_zh.casefold()

    surface_forms = {s.casefold() for s in (source_label, candidate, canonical_zh) if s}
    if matched:
        for alias in (matched.get("aliases") or []):
            a_str = str(alias).strip()
            if a_str:
                surface_forms.add(a_str.casefold())

    def _seg_contains_term(sid: int) -> bool:
        raw_txt = str(indexed_segments[sid].get("text") or "").casefold()
        clean_txt = str((clean_map or {}).get(sid, raw_txt)).casefold()
        return any(sf in raw_txt or sf in clean_txt for sf in surface_forms)

    raw_sids = [
        sid for sid in (term.get("segment_ids") or [])
        if isinstance(sid, int) and not isinstance(sid, bool) and 0 <= sid < len(indexed_segments)
    ]
    verified_sids = [sid for sid in raw_sids if _seg_contains_term(sid)]

    if not verified_sids:
        search_pool = sorted(clean_map.keys()) if clean_map else list(range(len(indexed_segments)))
        verified_sids = [
            sid for sid in search_pool
            if 0 <= sid < len(indexed_segments) and _seg_contains_term(sid)
        ]

    if not verified_sids:
        return False

    times = sorted({float(indexed_segments[sid]["start"]) for sid in verified_sids})

    pinyin = str((matched or {}).get("pinyin") or term.get("pinyin") or "").strip()
    term_en = str((matched or {}).get("en") or term.get("term_en") or "").strip()
    meaning_vi = str((matched or {}).get("vi") or term.get("meaning_vi") or "").strip()
    explanation_vi = str(term.get("explanation_vi") or "").strip()
    original_label = source_label or canonical_zh

    if reg_key not in term_registry:
        term_registry[reg_key] = {
            "term_zh": canonical_zh,
            "term_original": original_label,
            "term_originals": [original_label],
            "pinyin": pinyin,
            "term_en": term_en,
            "meaning_vi": meaning_vi,
            "explanation_vi": explanation_vi,
            "timestamps": times,
            "timestamps_formatted": [_format_timestamp(t) for t in times],
            "occurrence_count": len(times),
        }
    else:
        existing = term_registry[reg_key]
        existing_folded = {x.casefold() for x in existing["term_originals"]}
        if original_label.casefold() not in existing_folded:
            existing["term_originals"].append(original_label)

        merged_times = sorted(set(existing["timestamps"]) | set(times))
        existing["timestamps"] = merged_times
        existing["timestamps_formatted"] = [_format_timestamp(t) for t in merged_times]
        existing["occurrence_count"] = len(merged_times)

        for field, value in [
            ("pinyin", pinyin),
            ("term_en", term_en),
            ("meaning_vi", meaning_vi),
            ("explanation_vi", explanation_vi),
        ]:
            if not existing.get(field) and value:
                existing[field] = value

    return True

def validate_correction(
    corr: Dict[str, Any],
    indexed_segments: List[Dict[str, Any]],
    clean_map: Dict[int, str],
) -> Optional[Dict[str, Any]]:
    """Verify a Gemini correction against raw ASR text and cleaned text."""
    if not isinstance(corr, dict):
        return None

    sid = corr.get("segment_id")
    if not isinstance(sid, int) or isinstance(sid, bool) or not (0 <= sid < len(indexed_segments)):
        return None

    orig = str(corr.get("original") or "").strip()
    fixed = str(corr.get("corrected") or "").strip()
    if not orig or not fixed or orig == fixed:
        return None

    raw_text = str(indexed_segments[sid].get("text") or "")
    clean_text = str(clean_map.get(sid, raw_text))

    if orig not in raw_text:
        return None
    if fixed not in clean_text:
        return None

    return {
        "segment_id": sid,
        "timestamp_sec": indexed_segments[sid]["start"],
        "original": orig,
        "corrected": fixed,
        "reason": str(corr.get("reason") or "").strip(),
    }


def enhance_transcript(
    segments: List[Dict[str, Any]],
    course_name: Optional[str] = None,
    extra_keywords: Optional[List[str]] = None,
    slide_keywords: Optional[List[str]] = None,
    batch_size: int = 70,
    glossary_path: Optional[Path] = None,
) -> Dict[str, Any]:
    client, model_name = _get_gemini_client()

    glossary = load_glossary(glossary_path)
    final_course = course_name or glossary.get("course_name", "商業智慧與 Power BI")
    glossary_terms = list(glossary.get("terms", []))

    merged_keywords = list(extra_keywords or []) + list(slide_keywords or [])
    if merged_keywords:
        existing = {t["zh"].lower() for t in glossary_terms}
        for kw in merged_keywords:
            kw_clean = str(kw or "").strip()
            if kw_clean and kw_clean.lower() not in existing:
                glossary_terms.append({"zh": kw_clean, "en": "", "vi": "Thuật ngữ từ slide bài giảng"})
                existing.add(kw_clean.lower())

    glossary_index = build_glossary_index(glossary_terms)

    indexed_segments = [
        {"id": idx, "start": seg["start"], "end": seg["end"], "text": seg["text"]}
        for idx, seg in enumerate(segments)
    ]

    clean_map: Dict[int, str] = {}
    all_corrections: List[Dict[str, Any]] = []
    term_registry: Dict[str, Dict[str, Any]] = {}

    total_batches = (len(indexed_segments) + batch_size - 1) // batch_size
    t0 = time.perf_counter()

    for b in range(total_batches):
        batch = indexed_segments[b * batch_size : (b + 1) * batch_size]
        print(f"[LLM Post-Process] Đang xử lý lô {b + 1}/{total_batches} ({len(batch)} đoạn)...")
        prompt = build_prompt(batch, final_course, glossary_terms)
        data = call_gemini_json(client, model_name, prompt)

        for item in data.get("segments", []):
            sid = item.get("id")
            if isinstance(sid, int) and item.get("text_clean"):
                clean_map[sid] = item["text_clean"].strip()

        for corr in data.get("corrections", []):
            verified = validate_correction(corr, indexed_segments, clean_map)
            if verified is not None:
                all_corrections.append(verified)
        for term in data.get("terms", []):
            if isinstance(term, dict):
                add_extracted_term(
                    term,
                    glossary_index,
                    indexed_segments,
                    term_registry,
                    clean_map,
                )

        if b < total_batches - 1:
            time.sleep(1.5)

    layered_segments = []
    for seg in indexed_segments:
        sid = seg["id"]
        layered_segments.append({
            "id": sid,
            "start": seg["start"],
            "end": seg["end"],
            "text_raw": seg["text"],
            "text_clean": clean_map.get(sid, seg["text"]),
        })

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "llm_model": model_name,
        "course_name": final_course,
        "processing_seconds": elapsed,
        "layer1_raw_text": "".join(s["text_raw"] for s in layered_segments),
        "layer2_clean_text": "".join(s["text_clean"] for s in layered_segments),
        "segments": layered_segments,
        "corrections": all_corrections,
        "terms": list(term_registry.values()),
    }


def _parse_mmss_to_seconds(label: str) -> Optional[float]:
    """Convert 'MM:SS' or 'HH:MM:SS' into seconds."""
    cleaned = str(label or "").strip().strip("[]")
    parts = cleaned.split(":")
    try:
        if len(parts) == 2:
            return float(int(parts[0]) * 60 + float(parts[1]))
        if len(parts) == 3:
            return float(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]))
    except ValueError:
        return None
    return None


def _get_gemini_client() -> tuple[genai.Client, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "DAN_KEY_CUA_BAN_VAO_DAY":
        raise RuntimeError("Chưa cấu hình GEMINI_API_KEY trong file .env")
    model_name = (os.getenv("GEMINI_MODEL") or "").strip() or "gemini-2.5-flash"
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=_GEMINI_HTTP_TIMEOUT_MS),
    ), model_name


def _lang_instruction(ui_lang: str) -> str:
    if ui_lang == "en":
        return "Respond in clear academic English (keep original Traditional Chinese / English technical terms in parentheses)."
    if ui_lang == "zh-TW":
        return "請使用台灣繁體中文回答（不可使用簡體字，並保留中英專業術語）。"
    return "Trả lời bằng tiếng Việt dễ hiểu cho sinh viên quốc tế (giữ nguyên thuật ngữ tiếng Trung Phồn thể / tiếng Anh trong ngoặc)."


def _not_found_instruction(ui_lang: str) -> str:
    if ui_lang == "en":
        return "If the lecture and slides do not cover this question, state clearly: 'The current lecture and slides do not cover this topic.' Never speculate or fabricate."
    if ui_lang == "zh-TW":
        return "若課程逐字稿與投影片皆未提及此內容，請明確回答：「目前的課程逐字稿與投影片尚未提及此內容。」絕不猜測或憑空捏造。"
    return "Nếu bài giảng và slide không đề cập đến thông tin này, hãy nói rõ: 'Bài giảng và slide hiện tại chưa đề cập đến nội dung này.' — tuyệt đối không suy đoán hay bịa đặt."


def _format_chat_history(history: Optional[List[Dict[str, str]]], max_turns: int = 6) -> tuple[str, str]:
    """Normalize up to max_turns recent Q&A turns into prompt text and extra RAG query terms."""
    if not history:
        return "", ""
    lines: List[str] = []
    recent_user_queries: List[str] = []
    is_role_based = any(isinstance(m, dict) and "role" in m for m in history)
    trimmed = history[-(max_turns * 2) :] if is_role_based else history[-max_turns:]

    for item in trimmed:
        if not isinstance(item, dict):
            continue
        if "role" in item:
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()[:400]
            if not content:
                continue
            label = "學生" if role == "user" else "助教"
            lines.append(f"{label}：{content}")
            if role == "user":
                recent_user_queries.append(content)
        else:
            q_txt = str(item.get("question") or "").strip()[:300]
            a_txt = str(item.get("answer") or "").strip()[:400]
            if q_txt:
                lines.append(f"學生：{q_txt}")
                recent_user_queries.append(q_txt)
            if a_txt:
                lines.append(f"助教：{a_txt}")

    extra_query = " ".join(recent_user_queries[-2:])
    return "\n".join(lines), extra_query


def _select_relevant_segments(
    segments: List[Dict[str, Any]],
    query: str,
    max_segments: int = 60,
) -> List[Dict[str, Any]]:
    """Return all segments for short/medium lectures, or top relevant segments + neighbors for long ones."""
    if len(segments) <= max_segments:
        return segments

    from app.slide_parser import _tokenize_for_rag

    q_tokens = _tokenize_for_rag(query)
    if not q_tokens:
        return segments[:max_segments]

    scored: List[tuple[float, int]] = []
    for idx, seg in enumerate(segments):
        txt = str(seg.get("text_clean") or seg.get("text_raw") or seg.get("text") or "")
        doc_tokens = _tokenize_for_rag(txt)
        score = sum(
            (2.5 if tok.startswith("en:") else 2.0 if tok.startswith("c2:") else 0.5) * q_tf
            for tok, q_tf in q_tokens.items()
            if doc_tokens.get(tok, 0) > 0
        )
        scored.append((score, idx))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_indices: set[int] = set()
    for score, idx in scored:
        if score <= 0 and len(chosen_indices) >= 20:
            break
        for neighbor in (idx - 1, idx, idx + 1):
            if 0 <= neighbor < len(segments):
                chosen_indices.add(neighbor)
        if len(chosen_indices) >= max_segments:
            break

    return [segments[i] for i in sorted(chosen_indices)]


def answer_lecture_question(
    segments: List[Dict[str, Any]],
    question: str,
    course_name: str = "商業智慧與 Power BI（資料視覺化）",
    ui_lang: str = "vi",
    slide_pages: Optional[List[Dict[str, Any]]] = None,
    history: Optional[List[Dict[str, str]]] = None,
    terms: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Contextual Q&A grounded strictly in lecture segments, slide RAG context, and extracted terms."""
    from app.slide_parser import build_slide_rag_context

    q_clean = (question or "").strip()
    if not q_clean:
        raise ValueError("Question must not be empty.")
    if not segments:
        raise ValueError("No lecture segments available for Q&A.")

    client, model_name = _get_gemini_client()

    history_block_text, history_query = _format_chat_history(history, max_turns=6)
    rag_query = f"{history_query} {q_clean}".strip() if history_query else q_clean

    # Cross-lingual bridge: expand Vietnamese/English term mentions in query with their zh/en forms for Slide RAG
    if terms:
        q_low = rag_query.casefold()
        extra_rag_terms: List[str] = []
        for t in terms:
            if not isinstance(t, dict):
                continue
            vi = str(t.get("meaning_vi") or "").strip()
            en = str(t.get("term_en") or "").strip()
            zh = str(t.get("term_zh") or "").strip()
            if (vi and vi.casefold() in q_low) or (en and en.casefold() in q_low):
                if zh:
                    extra_rag_terms.append(zh)
                if en:
                    extra_rag_terms.append(en)
        if extra_rag_terms:
            rag_query = f"{rag_query} {' '.join(extra_rag_terms)}"

    selected_segments = _select_relevant_segments(segments, rag_query)
    lines = []
    for seg in selected_segments:
        start_sec = float(seg.get("start") or 0.0)
        txt = str(seg.get("text_clean") or seg.get("text_raw") or seg.get("text") or "").strip()
        if txt:
            lines.append(f"[{_format_timestamp(start_sec)}] {txt}")

    transcript_context = "\n".join(lines)
    slide_context = build_slide_rag_context(slide_pages or [], rag_query, top_k=4) if slide_pages else ""

    term_lines = []
    for t in (terms or [])[:30]:
        if not isinstance(t, dict) or not t.get("term_zh"):
            continue
        zh = str(t.get("term_zh") or "").strip()
        en = str(t.get("term_en") or "").strip()
        vi = str(t.get("meaning_vi") or "").strip()
        term_lines.append(f"- {zh}" + (f" ({en})" if en else "") + (f": {vi}" if vi else ""))
    terms_block = f"\n\n【課程專業術語表】：\n" + "\n".join(term_lines) if term_lines else ""
    history_block = f"\n\n【最近對話紀錄（供理解追問脈絡）】：\n{history_block_text}" if history_block_text else ""

    not_found_rule = _not_found_instruction(ui_lang)
    if slide_context:
        source_rule = (
            f"1. **嚴格禁止憑空捏造**：只能依據【課程逐字稿】、【相關投影片內容】與【課程專業術語表】作答。{not_found_rule}\n"
            "2. 引用逐字稿時**必須附上時間戳記** `[MM:SS]`（例如 `[00:48]`）；引用投影片內容時**請附上頁碼標籤** `[Slide N]`（例如 `[Slide 3]`），結合兩者給出精準解答。"
        )
        slide_block = f"\n\n【相關投影片內容（Slide RAG）】：\n{slide_context}"
    else:
        source_rule = (
            f"1. **嚴格禁止憑空捏造**：只能依據【課程逐字稿】與【課程專業術語表】作答。{not_found_rule}\n"
            "2. 回答內文中**必須附上對應的時間戳記引用**，格式嚴格為 `[MM:SS]`（例如 `[00:48]`、`[02:15]`），讓學生點擊即可跳轉收聽。"
        )
        slide_block = ""

    prompt = f"""你是台灣大學專業課程助教「StudyMate」。
課程名稱：{course_name}
語言要求：{_lang_instruction(ui_lang)}

請嚴格根據下方課堂資料回答學生的問題：
{source_rule}
3. 請同時在 `citations` 陣列列出引用的時間點與原句摘錄。
4. 請在 `suggested_questions` 陣列提供 2～3 個簡短、與本堂課逐字稿或投影片直接相關的延伸提問（使用與回答相同的語言）。

請輸出合法 JSON：
{{
  "answer": "包含 [MM:SS]（及適當時的 [Slide N]）引用的完整回答",
  "citations": [
    {{"timestamp": "00:48", "quote": "逐字稿原句摘錄"}}
  ],
  "suggested_questions": [
    "簡短延伸問題 1？",
    "簡短延伸問題 2？"
  ]
}}
{history_block}

【學生問題】：{q_clean}

【課程逐字稿】：
{transcript_context}{slide_block}{terms_block}
"""
    data = call_gemini_json(client, model_name, prompt)
    answer = str(data.get("answer") or "").strip()

    max_sec = max(float(s.get("end") or s.get("start") or 0.0) for s in segments)
    citations: List[Dict[str, Any]] = []
    seen_ts: set[str] = set()

    for c in data.get("citations") or []:
        if not isinstance(c, dict):
            continue
        raw_ts = str(c.get("timestamp") or "").strip().strip("[]")
        sec = _parse_mmss_to_seconds(raw_ts)
        if sec is None or sec < 0 or (max_sec > 0 and sec > max_sec + 5):
            continue
        norm_ts = _format_timestamp(sec)
        if norm_ts not in seen_ts:
            seen_ts.add(norm_ts)
            citations.append(
                {
                    "timestamp": norm_ts,
                    "seconds": round(sec, 2),
                    "quote": str(c.get("quote") or "").strip(),
                }
            )

    # Also extract any inline [MM:SS] from answer text
    for match in re.findall(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]", answer):
        sec = _parse_mmss_to_seconds(match)
        if sec is not None and 0 <= sec <= max_sec + 5:
            norm_ts = _format_timestamp(sec)
            if norm_ts not in seen_ts:
                seen_ts.add(norm_ts)
                citations.append({"timestamp": norm_ts, "seconds": round(sec, 2), "quote": ""})

    # Ensure inline [MM:SS] citation appears in answer if citations exist
    if citations and not re.search(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", answer):
        tags = " ".join(f"[{c['timestamp']}]" for c in citations[:3])
        answer = f"{answer} {tags}".strip()

    suggested_questions: List[str] = []
    seen_sq: set[str] = set()
    for item in data.get("suggested_questions") or []:
        q_item = str(item or "").strip()
        if q_item and q_item.casefold() not in seen_sq:
            seen_sq.add(q_item.casefold())
            suggested_questions.append(q_item)
        if len(suggested_questions) >= 3:
            break

    return {
        "question": q_clean,
        "answer": answer,
        "citations": citations,
        "suggested_questions": suggested_questions,
        "slide_context_used": bool(slide_context),
        "llm_model": model_name,
    }


def generate_study_summary(
    segments: List[Dict[str, Any]],
    terms: Optional[List[Dict[str, Any]]] = None,
    course_name: str = "商業智慧與 Power BI（資料視覺化）",
    ui_lang: str = "vi",
) -> Dict[str, Any]:
    """Generate timestamped structured outline and 3-5 terminology flashcards."""
    if not segments:
        raise ValueError("No lecture segments available to summarize.")

    client, model_name = _get_gemini_client()

    lines = []
    for seg in segments:
        start_sec = float(seg.get("start") or 0.0)
        txt = str(seg.get("text_clean") or seg.get("text_raw") or seg.get("text") or "").strip()
        if txt:
            lines.append(f"[{_format_timestamp(start_sec)}] {txt}")

    term_list = terms or []
    term_context = "\n".join(
        f"- {t.get('term_zh')} ({t.get('term_en', '')}): {t.get('meaning_vi', '')}"
        for t in term_list[:30]
        if isinstance(t, dict) and t.get("term_zh")
    ) or "（請直接從逐字稿挑選核心專業術語）"

    prompt = f"""你是台灣大學專業課程助教「StudyMate」。
課程名稱：{course_name}
語言要求：{_lang_instruction(ui_lang)}

請根據下方【課程逐字稿】與【重點術語】產生課後複習資料：
1. `outline`：依時間順序整理 3～6 個課程段落重點，每段包含起始時間 `timestamp`（格式 `MM:SS`）、標題 `title` 與 1～3 條重點 `points`。
2. `flashcards`：根據本課專業術語設計 **3～5 題自我檢測問答卡**，每題包含 `term_zh`（繁體中文術語）、`term_en`、`timestamp`（`MM:SS`）、`question`（貼合課堂情境的提問）與 `answer`（清晰簡潔的解答）。

請嚴格輸出合法 JSON：
{{
  "outline": [
    {{"timestamp": "00:00", "title": "段落標題", "points": ["重點一", "重點二"]}}
  ],
  "flashcards": [
    {{
      "term_zh": "合併儲存格",
      "term_en": "Merged Cells",
      "timestamp": "00:48",
      "question": "問題內容",
      "answer": "標準解答"
    }}
  ]
}}

【重點術語】：
{term_context}

【課程逐字稿】：
{chr(10).join(lines)}
"""
    data = call_gemini_json(client, model_name, prompt)

    outline_out: List[Dict[str, Any]] = []
    for item in data.get("outline") or []:
        if not isinstance(item, dict):
            continue
        raw_ts = str(item.get("timestamp") or "00:00").strip().strip("[]")
        sec = _parse_mmss_to_seconds(raw_ts) or 0.0
        pts = [str(p).strip() for p in (item.get("points") or []) if str(p).strip()]
        title = str(item.get("title") or "").strip()
        if title or pts:
            outline_out.append(
                {
                    "timestamp": _format_timestamp(sec),
                    "seconds": round(max(0.0, sec), 2),
                    "title": title,
                    "points": pts,
                }
            )

    cards_out: List[Dict[str, Any]] = []
    for card in (data.get("flashcards") or [])[:5]:
        if not isinstance(card, dict):
            continue
        q = str(card.get("question") or "").strip()
        a = str(card.get("answer") or "").strip()
        if not q or not a:
            continue
        raw_ts = str(card.get("timestamp") or "00:00").strip().strip("[]")
        sec = _parse_mmss_to_seconds(raw_ts) or 0.0
        cards_out.append(
            {
                "term_zh": str(card.get("term_zh") or "").strip(),
                "term_en": str(card.get("term_en") or "").strip(),
                "timestamp": _format_timestamp(sec),
                "seconds": round(max(0.0, sec), 2),
                "question": q,
                "answer": a,
            }
        )

    return {
        "course_name": course_name,
        "outline": outline_out,
        "flashcards": cards_out,
        "llm_model": model_name,
    }


if __name__ == "__main__":
    src = ROOT / "benchmark_out" / "breeze_int8.json"
    out_json = ROOT / "benchmark_out" / "breeze_int8_enhanced.json"
    out_txt = ROOT / "benchmark_out" / "breeze_int8_enhanced.txt"

    raw_data = json.loads(src.read_text(encoding="utf-8-sig"))
    print(f"Đọc {len(raw_data['segments'])} đoạn từ {src.name}...")

    enhanced = enhance_transcript(raw_data["segments"])
    out_json.write_text(json.dumps(enhanced, ensure_ascii=False, indent=2), encoding="utf-8")
    out_txt.write_text(enhanced["layer2_clean_text"], encoding="utf-8")

    print("\n=== HOÀN TẤT HẬU KỲ 3 LỚP ===")
    print(f"Thời gian xử lý LLM : {enhanced['processing_seconds']}s")
    print(f"Số lỗi đã sửa       : {len(enhanced['corrections'])}")
    print(f"Số thuật ngữ trích  : {len(enhanced['terms'])}")
    print("\n--- 10 ví dụ lỗi đã sửa ---")
    for c in enhanced["corrections"][:10]:
        print(f"  [{c['timestamp_sec']}s] {c['original']}  ==>  {c['corrected']}  ({c['reason']})")
    print("\n--- 8 ví dụ thuật ngữ trích xuất ---")
    for t in enhanced["terms"][:8]:
        print(f"  {t['term_zh']} ({t['pinyin']} | {t['term_en']}): {t['meaning_vi']}")