import io
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from pypdf import PdfReader
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

_OPENCC_CONVERTER: Optional[Any] = None
_OPENCC_INIT_TRIED = False

_ZH_STOP_EDGE_CHARS = frozenset(
    "的了在是和與及或有為將把被讓從到於以可能會有要不也都就而但若如此這那其中上下內外前後等個種項第的一二三四五六七八九十"
)

_ZH_STOP_WORDS = frozenset(
    {
        "目錄",
        "大綱",
        "課程",
        "章節",
        "範例",
        "練習",
        "總結",
        "結論",
        "參考",
        "問題",
        "討論",
        "謝謝",
        "簡介",
        "介紹",
        "說明",
        "步驟",
        "方法",
        "內容",
        "重點",
        "注意事項",
        "學習目標",
        "課程大綱",
        "參考資料",
    }
)

_EN_STOP_WORDS = frozenset(
    {
        "THE",
        "AND",
        "FOR",
        "WITH",
        "FROM",
        "THIS",
        "THAT",
        "ARE",
        "WAS",
        "WERE",
        "HAS",
        "HAVE",
        "HAD",
        "NOT",
        "BUT",
        "YOU",
        "YOUR",
        "ALL",
        "CAN",
        "WILL",
        "INTO",
        "OVER",
        "PAGE",
        "SLIDE",
        "CHAPTER",
        "SECTION",
        "NOTE",
        "NOTES",
        "EXAMPLE",
        "EXAMPLES",
        "TODO",
        "HTTP",
        "HTTPS",
        "WWW",
    }
)

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_EN_MULTI_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)*(?:\s+[A-Z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)*){1,3}\b"
)
_EN_SINGLE_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
_LATIN_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _to_traditional_zh(text: str) -> str:
    """Convert Simplified Chinese text to Taiwan Traditional Chinese if opencc is available."""
    global _OPENCC_CONVERTER, _OPENCC_INIT_TRIED
    if not text:
        return text
    if not _OPENCC_INIT_TRIED:
        _OPENCC_INIT_TRIED = True
        try:
            from opencc import OpenCC  # type: ignore

            _OPENCC_CONVERTER = OpenCC("s2twp")
        except Exception:
            _OPENCC_CONVERTER = None
    if _OPENCC_CONVERTER is not None:
        return _OPENCC_CONVERTER.convert(text)
    return text


def _normalize_slide_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        cleaned = re.sub(r"[ \t\u3000]+", " ", line).strip()
        if cleaned:
            lines.append(cleaned)
    return _to_traditional_zh("\n".join(lines))


def _extract_pptx_shape_lines(shapes: Any) -> list[str]:
    lines: list[str] = []
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            lines.extend(_extract_pptx_shape_lines(shape.shapes))
            continue
        if shape.has_text_frame:
            for paragraph in shape.text_frame.paragraphs:
                text = paragraph.text.strip()
                if text:
                    lines.append(text)
        if shape.has_table:
            for row in shape.table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
    return lines


def extract_text_from_slide_bytes(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract per-page text from a .pdf or .pptx file in memory.

    Returns a list of ``{"page": <1-based int>, "text": <str>}`` dicts for non-empty pages,
    with Chinese text normalized to Traditional Chinese (Taiwan) when OpenCC is available.
    """
    if not file_bytes:
        raise ValueError("Slide file is empty.")

    ext = Path(filename or "").suffix.lower()
    if ext not in {".pdf", ".pptx"}:
        raise ValueError(f"Unsupported slide format: '{ext or filename}'. Only .pdf and .pptx are supported.")

    pages: list[dict] = []
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        for idx, page in enumerate(reader.pages, start=1):
            cleaned = _normalize_slide_text(page.extract_text() or "")
            if cleaned:
                pages.append({"page": idx, "text": cleaned})
    else:
        prs = Presentation(io.BytesIO(file_bytes))
        for idx, slide in enumerate(prs.slides, start=1):
            lines = _extract_pptx_shape_lines(slide.shapes)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()
                if notes_text:
                    lines.append(notes_text)
            cleaned = _normalize_slide_text("\n".join(lines))
            if cleaned:
                pages.append({"page": idx, "text": cleaned})

    return pages


def _is_valid_zh_term(term: str) -> bool:
    if not (2 <= len(term) <= 8):
        return False
    if term in _ZH_STOP_WORDS:
        return False
    if term[0] in _ZH_STOP_EDGE_CHARS or term[-1] in _ZH_STOP_EDGE_CHARS:
        return False
    return True


def _is_valid_en_term(term: str) -> bool:
    parts = term.split()
    if not parts:
        return False
    if len(parts) == 1:
        upper = parts[0].upper()
        if len(upper) < 2 or upper in _EN_STOP_WORDS or upper.isdigit():
            return False
        return True
    # Multi-word phrase: at least one meaningful non-stop word
    meaningful = [p for p in parts if p.upper() not in _EN_STOP_WORDS]
    return len(meaningful) >= 1


def extract_keywords_from_slides(pages: list[dict], max_terms: int = 40) -> list[str]:
    """Extract prominent Chinese (2-8 chars) and English/acronym domain terms from slide pages."""
    if not pages or max_terms <= 0:
        return []

    zh_freq: Counter[str] = Counter()
    zh_title_hits: Counter[str] = Counter()
    zh_ngram_freq: Counter[str] = Counter()

    en_freq: Counter[str] = Counter()
    en_title_hits: Counter[str] = Counter()
    en_canonical: dict[str, Counter[str]] = {}

    for page in pages:
        text = _normalize_slide_text(str(page.get("text") or ""))
        if not text:
            continue
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if not lines:
            continue
        title_line = lines[0]

        # Extract English multi-word phrases and acronyms/identifiers per line
        for line_idx, line in enumerate(lines):
            is_title = line_idx == 0
            found_multi = [m.group(0).strip() for m in _EN_MULTI_RE.finditer(line)]
            found_single = [m.group(0).strip() for m in _EN_SINGLE_RE.finditer(line)]

            for term in found_multi + found_single:
                if not _is_valid_en_term(term):
                    continue
                key = term.lower()
                en_freq[key] += 1
                if is_title:
                    en_title_hits[key] += 1
                en_canonical.setdefault(key, Counter())[term] += 1

            # Extract Chinese runs (trim leading/trailing function chars first)
            for raw_run in _CJK_RUN_RE.findall(line):
                run = raw_run.strip("".join(_ZH_STOP_EDGE_CHARS))
                if not run:
                    continue
                if _is_valid_zh_term(run):
                    zh_freq[run] += 1
                    if is_title:
                        zh_title_hits[run] += 1
                if len(run) >= 4:
                    # Collect 2-6 char n-grams so repeated terms match across short & long runs
                    max_n = min(6, len(run))
                    for n in range(2, max_n + 1):
                        for i in range(len(run) - n + 1):
                            gram = run[i : i + n]
                            if _is_valid_zh_term(gram):
                                zh_ngram_freq[gram] += 1

    # Merge repeated n-grams into Chinese candidates
    zh_candidates: dict[str, int] = {}
    for term, count in zh_freq.items():
        if count >= 2 or zh_title_hits[term] > 0:
            zh_candidates[term] = count
    for gram, count in zh_ngram_freq.items():
        if count >= 2:
            zh_candidates[gram] = max(zh_candidates.get(gram, 0), count)

    # Prune Chinese substrings subsumed by a longer term with at least the same count
    zh_sorted_by_len = sorted(zh_candidates.keys(), key=lambda s: (-len(s), s))
    kept_zh: dict[str, int] = {}
    for term in zh_sorted_by_len:
        count = zh_candidates[term]
        if any(term in longer and kept_zh[longer] >= count for longer in kept_zh):
            continue
        kept_zh[term] = count

    # Resolve English canonical casing and prune single words fully subsumed by a multi-word phrase
    en_resolved: dict[str, tuple[str, int, int]] = {}
    for key, count in en_freq.items():
        canonical = en_canonical[key].most_common(1)[0][0]
        en_resolved[key] = (canonical, count, en_title_hits[key])

    multi_en_keys = [k for k in en_resolved if " " in k]
    kept_en: dict[str, tuple[str, int, int]] = {}
    for key, info in en_resolved.items():
        if " " not in key:
            count = info[1]
            # Drop single word if it only appears as part of a multi-word phrase
            subsumed = sum(
                en_resolved[mk][1]
                for mk in multi_en_keys
                if key in mk.split()
            )
            if subsumed >= count:
                continue
        kept_en[key] = info

    # Score and rank all candidates
    scored: list[tuple[float, int, str]] = []
    for term, count in kept_zh.items():
        score = float(count) + 2.5 * float(zh_title_hits[term]) + 0.1 * len(term)
        scored.append((score, len(term), term))

    for _key, (canonical, count, title_hits) in kept_en.items():
        multi_bonus = 1.2 if " " in canonical else 0.6
        score = float(count) + 2.0 * float(title_hits) + multi_bonus
        scored.append((score, len(canonical), canonical))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2].lower()))
    return [term for _, _, term in scored[:max_terms]]


def _tokenize_for_rag(text: str) -> Counter[str]:
    """Tokenize mixed Chinese/English text into Latin words, CJK bigrams, and CJK unigrams."""
    normalized = _to_traditional_zh(text).lower()
    tokens: Counter[str] = Counter()

    for word in _LATIN_TOKEN_RE.findall(normalized):
        if word.upper() not in _EN_STOP_WORDS:
            tokens[f"en:{word}"] += 1

    for run in _CJK_RUN_RE.findall(normalized):
        for ch in run:
            if ch not in _ZH_STOP_EDGE_CHARS:
                tokens[f"c1:{ch}"] += 1
        for i in range(len(run) - 1):
            tokens[f"c2:{run[i : i + 2]}"] += 1

    return tokens


def build_slide_rag_context(
    pages: list[dict],
    question: str,
    top_k: int = 4,
    max_chars_per_slide: int = 1200,
) -> str:
    """Retrieve the top_k most relevant slide pages for a question and format them for /ask context."""
    if not pages or top_k <= 0 or not (question or "").strip():
        return ""

    query_tokens = _tokenize_for_rag(question)
    if not query_tokens:
        return ""

    prepared: list[tuple[int, str, Counter[str], Counter[str]]] = []
    doc_freq: Counter[str] = Counter()

    for idx, page in enumerate(pages, start=1):
        text = _normalize_slide_text(str(page.get("text") or ""))
        if not text:
            continue
        page_num = int(page.get("page") or idx)
        title_line = text.split("\n", 1)[0]
        doc_tokens = _tokenize_for_rag(text)
        title_tokens = _tokenize_for_rag(title_line)
        for tok in doc_tokens:
            doc_freq[tok] += 1
        prepared.append((page_num, text, doc_tokens, title_tokens))

    if not prepared:
        return ""

    num_docs = len(prepared)
    scored_pages: list[tuple[float, int, str]] = []

    for page_num, text, doc_tokens, title_tokens in prepared:
        score = 0.0
        for tok, q_tf in query_tokens.items():
            tf = doc_tokens.get(tok, 0)
            if tf <= 0:
                continue
            df = doc_freq[tok]
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            if tok.startswith("en:"):
                weight = 2.5
            elif tok.startswith("c2:"):
                weight = 2.0
            else:
                weight = 0.6
            title_boost = 1.5 if title_tokens.get(tok, 0) > 0 else 1.0
            score += weight * idf * (1.0 + math.log(tf)) * q_tf * title_boost

        if score > 0.0:
            scored_pages.append((score, page_num, text))

    if not scored_pages:
        return ""

    scored_pages.sort(key=lambda item: (-item[0], item[1]))
    selected = scored_pages[:top_k]

    blocks: list[str] = []
    for _score, page_num, text in selected:
        snippet = text if len(text) <= max_chars_per_slide else text[:max_chars_per_slide].rstrip() + "..."
        blocks.append(f"[Slide {page_num}]\n{snippet}")

    return "\n\n".join(blocks)
