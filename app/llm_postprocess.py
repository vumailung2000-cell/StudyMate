import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def load_glossary(glossary_path: Optional[Path] = None) -> Dict[str, Any]:
    path = glossary_path or (ROOT / "data" / "glossary_powerbi.json")
    if not path.exists():
        return {"course_name": "資訊管理專業課程", "terms": []}
    return json.loads(path.read_text(encoding="utf-8-sig"))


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


def call_gemini_json(client: genai.Client, model_name: str, prompt: str, retries: int = 2) -> Dict[str, Any]:
    # Tu dong chuyen model du phong neu model chinh bi 503 (qua tai) hoac 429 (het luot)
    fallback_chain = []
    for m in [model_name, "gemini-3.6-flash", "gemini-2.5-flash", "gemini-3.5-flash-lite"]:
        if m and m not in fallback_chain:
            fallback_chain.append(m)

    last_err = None
    for m in fallback_chain:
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
                text = (response.text or "").strip()
                if text.startswith("```"):
                    text = text.strip("`")
                    if text.startswith("json"):
                        text = text[4:].strip()
                if m != model_name:
                    print(f"  [Du phong] Da xu ly thanh cong bang {m}")
                return json.loads(text)
            except Exception as e:
                last_err = e
                msg = str(e)
                print(f"  [Canh bao] {m} (lan {attempt}/{retries}) loi: {msg[:120]}")
                if "limit: 0" in msg or "404" in msg or "503" in msg or "UNAVAILABLE" in msg:
                    break
                if attempt < retries:
                    time.sleep(1.5 * attempt)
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
) -> Dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "DAN_KEY_CUA_BAN_VAO_DAY":
        raise RuntimeError("Chưa cấu hình GEMINI_API_KEY trong file .env")

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip()
    client = genai.Client(api_key=api_key)

    glossary = load_glossary()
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
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip()
    return genai.Client(api_key=api_key), model_name


def _lang_instruction(ui_lang: str) -> str:
    if ui_lang == "en":
        return "Respond in clear academic English (keep original Traditional Chinese / English technical terms in parentheses)."
    if ui_lang == "zh-TW":
        return "請使用台灣繁體中文回答（不可使用簡體字，並保留中英專業術語）。"
    return "Trả lời bằng tiếng Việt dễ hiểu cho sinh viên quốc tế (giữ nguyên thuật ngữ tiếng Trung Phồn thể / tiếng Anh trong ngoặc)."


def answer_lecture_question(
    segments: List[Dict[str, Any]],
    question: str,
    course_name: str = "商業智慧與 Power BI（資料視覺化）",
    ui_lang: str = "vi",
    slide_pages: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Contextual Q&A grounded strictly in lecture segments (and optional slide RAG context)."""
    import re
    from app.slide_parser import build_slide_rag_context

    q_clean = (question or "").strip()
    if not q_clean:
        raise ValueError("Question must not be empty.")
    if not segments:
        raise ValueError("No lecture segments available for Q&A.")

    client, model_name = _get_gemini_client()

    lines = []
    for seg in segments:
        start_sec = float(seg.get("start") or 0.0)
        txt = str(seg.get("text_clean") or seg.get("text_raw") or seg.get("text") or "").strip()
        if txt:
            lines.append(f"[{_format_timestamp(start_sec)}] {txt}")

    transcript_context = "\n".join(lines)
    slide_context = build_slide_rag_context(slide_pages or [], q_clean, top_k=4) if slide_pages else ""

    if slide_context:
        source_rule = (
            "1. 只能依據【課程逐字稿】與【相關投影片內容】作答；若兩者皆未提及，請誠實說明課堂未提到，絕不憑空捏造。\n"
            "2. 引用逐字稿時**必須附上時間戳記** `[MM:SS]`（例如 `[00:48]`）；引用投影片內容時**請附上頁碼標籤** `[Slide N]`（例如 `[Slide 3]`），結合兩者給出精準解答。"
        )
        slide_block = f"\n\n【相關投影片內容（Slide RAG）】：\n{slide_context}"
    else:
        source_rule = (
            "1. 只能依據逐字稿內容作答；若逐字稿未提及，請誠實說明課堂未提到，絕不憑空捏造。\n"
            "2. 回答內文中**必須附上對應的時間戳記引用**，格式嚴格為 `[MM:SS]`（例如 `[00:48]`、`[02:15]`），讓學生點擊即可跳轉收聽。"
        )
        slide_block = ""

    prompt = f"""你是台灣大學專業課程助教「StudyMate」。
課程名稱：{course_name}
語言要求：{_lang_instruction(ui_lang)}

請嚴格根據下方課堂資料回答學生的問題：
{source_rule}
3. 請同時在 `citations` 陣列列出引用的時間點與原句摘錄。

請輸出合法 JSON：
{{
  "answer": "包含 [MM:SS]（及適當時的 [Slide N]）引用的完整回答",
  "citations": [
    {{"timestamp": "00:48", "quote": "逐字稿原句摘錄"}}
  ]
}}

【學生問題】：{q_clean}

【課程逐字稿】：
{transcript_context}{slide_block}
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

    return {
        "question": q_clean,
        "answer": answer,
        "citations": citations,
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