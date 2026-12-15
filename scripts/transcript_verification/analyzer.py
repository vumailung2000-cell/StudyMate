"""Three-way transcript comparison, Chinese/English error detection, and glossary cross-check."""
from __future__ import annotations

import difflib
import re
from typing import Any

from .aligner import AlignedUnit, ESTIMATED_CONFIDENCE_THRESHOLD, TextNormalizer
from .loaders import GlossaryEntry, TranscriptSource

DEFAULT_ENGLISH_WATCHLIST = (
    "Power BI",
    "Excel",
    "Dashboard",
    "DAX",
    "RELATED",
    "SUM",
    "MONTH",
    "Data Model",
    "Relationship",
    "Visualization",
)

ENGLISH_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+.-]*(?:\s+[A-Za-z][A-Za-z0-9_+.-]*)*")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?|[零一二兩三四五六七八九十百千萬億]+")
REPETITION_RE = re.compile(r"([\u4e00-\u9fff]{2,4})\1")


def _extract_english_tokens(text: str) -> list[str]:
    if not text:
        return []
    tokens = [m.group(0).strip() for m in ENGLISH_TOKEN_RE.finditer(text)]
    # Preserve order, deduplicate case-insensitively
    seen: set[str] = set()
    result: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            result.append(tok)
    return result


def _extract_numbers(text: str) -> list[str]:
    return [m.group(0) for m in NUMBER_RE.finditer(text or "")]


def _detect_repetitions(text: str) -> list[str]:
    return sorted({m.group(0) for m in REPETITION_RE.finditer(text or "")})


def _compute_diff_spans(text: str, peer_texts: list[str], normalizer: TextNormalizer) -> list[dict[str, Any]]:
    """Compute character-level diff spans on original text against all non-empty peers without mutating it."""
    if not text:
        return []
    non_empty_peers = [p for p in peer_texts if p and p.strip()]
    if not non_empty_peers:
        return [{"text": text, "diff": True}]

    norm_a, map_a = normalizer.normalize_with_index_map(text)
    if not norm_a:
        return [{"text": text, "diff": False}]

    diff_flags = [False] * len(text)
    for peer_text in non_empty_peers:
        norm_b = normalizer.normalize(peer_text)
        matcher = difflib.SequenceMatcher(None, norm_a, norm_b, autojunk=False)
        for tag, i1, i2, _, _ in matcher.get_opcodes():
            if tag != "equal":
                for pos in range(i1, i2):
                    if pos < len(map_a):
                        diff_flags[map_a[pos]] = True

    spans: list[dict[str, Any]] = []
    buf: list[str] = []
    cur_flag = diff_flags[0]
    for ch, flag in zip(text, diff_flags):
        if flag == cur_flag:
            buf.append(ch)
        else:
            spans.append({"text": "".join(buf), "diff": cur_flag})
            buf = [ch]
            cur_flag = flag
    if buf:
        spans.append({"text": "".join(buf), "diff": cur_flag})
    return spans


def _match_glossary(
    texts_by_source: dict[str, str],
    glossary: list[GlossaryEntry],
    normalizer: TextNormalizer,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Find glossary canonical terms and aliases across sources without mutating originals."""
    matches: list[dict[str, Any]] = []
    any_alias = False
    any_mismatch = False

    norm_by_source = {k: normalizer.normalize(v) for k, v in texts_by_source.items()}
    active_sources = [k for k, v in texts_by_source.items() if v.strip()]

    for entry in glossary:
        zh_norm = normalizer.normalize(entry.zh)
        en_norm = normalizer.normalize(entry.en) if entry.en else ""

        canonical_sources: list[str] = []
        alias_hits: list[dict[str, str]] = []

        for src_key, src_text in texts_by_source.items():
            if not src_text.strip():
                continue
            src_norm = norm_by_source[src_key]
            if (zh_norm and zh_norm in src_norm) or (en_norm and len(en_norm) >= 3 and en_norm in src_norm):
                canonical_sources.append(src_key)
            for alias in entry.aliases:
                alias_norm = normalizer.normalize(alias)
                if alias_norm and alias_norm in src_norm:
                    alias_hits.append({"source": src_key, "original_alias": alias})

        if canonical_sources or alias_hits:
            if alias_hits:
                any_alias = True
            if len(active_sources) >= 2 and 0 < len(canonical_sources) < len(active_sources):
                any_mismatch = True

            matches.append(
                {
                    "canonical_zh": entry.zh,
                    "en": entry.en,
                    "vi": entry.vi,
                    "pinyin": entry.pinyin,
                    "canonical_sources": canonical_sources,
                    "alias_hits": alias_hits,
                }
            )

    return matches, any_alias, any_mismatch


def _classify_agreement(
    texts_by_source: dict[str, str],
    unit: AlignedUnit,
    normalizer: TextNormalizer,
) -> tuple[str, list[str]]:
    """Classify into the 5 required agreement categories. Never treats majority as absolute truth."""
    non_empty = {k: normalizer.normalize(v) for k, v in texts_by_source.items() if v.strip()}

    if not non_empty:
        return "insufficient_alignment", ["insufficient_alignment"]
    if len(non_empty) == 1:
        return "single_source_only", ["single_source_only"]

    if unit.alignment_confidence is not None and unit.alignment_confidence < ESTIMATED_CONFIDENCE_THRESHOLD:
        return "insufficient_alignment", ["insufficient_alignment"]

    vals = list(non_empty.values())
    unique_vals = set(vals)

    if len(non_empty) == 3:
        if len(unique_vals) == 1:
            return "all_agree", []
        if len(unique_vals) == 2:
            return "two_agree_one_differs", ["two_agree_one_differs"]
        return "all_differ", ["all_differ"]

    # Exactly 2 non-empty sources
    if len(unique_vals) == 1:
        return "all_agree", []
    return "all_differ", ["all_differ"]


def _pairwise_similarity(sources: dict[str, TranscriptSource], normalizer: TextNormalizer) -> dict[str, float]:
    keys = list(sources.keys())
    sims: dict[str, float] = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            n1 = normalizer.normalize(sources[k1].full_text)
            n2 = normalizer.normalize(sources[k2].full_text)
            ratio = difflib.SequenceMatcher(None, n1, n2, autojunk=False).ratio() if (n1 or n2) else 0.0
            sims[f"{k1}_vs_{k2}"] = round(ratio, 4)
    return sims


def analyze_alignment(
    units: list[AlignedUnit],
    sources: dict[str, TranscriptSource],
    glossary: list[GlossaryEntry],
    normalizer: TextNormalizer,
    anchor_key: str | None,
) -> dict[str, Any]:
    """Run full 3-way analysis on aligned units and produce structured verification records."""
    watchlist_lower = {w.lower(): w for w in DEFAULT_ENGLISH_WATCHLIST}
    for entry in glossary:
        if entry.en:
            for part in re.split(r"[/()]", entry.en):
                tok = part.strip()
                if tok and any("A" <= c <= "Z" or "a" <= c <= "z" for c in tok):
                    watchlist_lower[tok.lower()] = tok

    items: list[dict[str, Any]] = []
    category_counts = {
        "all_agree": 0,
        "two_agree_one_differs": 0,
        "all_differ": 0,
        "single_source_only": 0,
        "insufficient_alignment": 0,
    }
    glossary_hit_segments = 0
    english_hit_segments = 0
    needs_review_count = 0

    for unit in units:
        texts = {
            "notebooklm": unit.slots["notebooklm"].text if "notebooklm" in unit.slots else "",
            "breeze": unit.slots["breeze"].text if "breeze" in unit.slots else "",
            "paraformer": unit.slots["paraformer"].text if "paraformer" in unit.slots else "",
        }
        available_texts = {k: v for k, v in texts.items() if k in sources}

        category, reasons = _classify_agreement(available_texts, unit, normalizer)
        category_counts[category] = category_counts.get(category, 0) + 1

        # Chinese error heuristics
        non_empty_norms = [normalizer.normalize(v) for v in available_texts.values() if v.strip()]
        if len(non_empty_norms) >= 2 and category != "all_agree":
            lengths = [len(n) for n in non_empty_norms]
            max_len, min_len = max(lengths), min(lengths)
            if max_len > 0 and (max_len - min_len) >= max(3, int(max_len * 0.25)):
                reasons.append("missing_or_extra_chars")
            else:
                reasons.append("possible_homophone")

        # Repetition check across all sources
        repetitions_found: dict[str, list[str]] = {}
        for k, v in available_texts.items():
            reps = _detect_repetitions(v)
            if reps:
                repetitions_found[k] = reps
        if repetitions_found:
            reasons.append("repetition")

        # Number mismatch check
        num_sets = {k: _extract_numbers(v) for k, v in available_texts.items() if v.strip()}
        if len(num_sets) >= 2 and any(num_sets.values()):
            unique_num_tuples = {tuple(v) for v in num_sets.values()}
            if len(unique_num_tuples) > 1:
                reasons.append("number_mismatch")

        # English code-switching check
        en_by_source = {k: _extract_english_tokens(v) for k, v in available_texts.items() if v.strip()}
        all_en_tokens: list[str] = []
        seen_en: set[str] = set()
        for toks in en_by_source.values():
            for t in toks:
                if t.lower() not in seen_en:
                    seen_en.add(t.lower())
                    all_en_tokens.append(t)

        has_english = len(all_en_tokens) > 0
        if has_english:
            english_hit_segments += 1
            if len(en_by_source) >= 2:
                lower_sets = [frozenset(t.lower() for t in toks) for toks in en_by_source.values()]
                if len(set(lower_sets)) > 1:
                    reasons.append("english_mismatch")

        # Glossary & alias check
        glossary_matches, any_alias, any_term_mismatch = _match_glossary(available_texts, glossary, normalizer)
        if glossary_matches:
            glossary_hit_segments += 1
        if any_alias:
            reasons.append("glossary_alias")
        if any_term_mismatch:
            reasons.append("glossary_term_mismatch")

        # Invalid timestamp warning
        if unit.timestamp_status == "invalid":
            reasons.append("invalid_timestamp")

        # Deduplicate reasons preserving order
        unique_reasons = list(dict.fromkeys(reasons))

        # Initial verification status: NEVER automatically set to 'verified'
        if category == "insufficient_alignment":
            verification_status = "insufficient_data"
        else:
            verification_status = "pending"

        needs_review = category != "all_agree" or bool(unique_reasons)
        if needs_review:
            needs_review_count += 1

        # Compute inline diff spans against all non-empty peers
        peer_order = [k for k in ("notebooklm", "breeze", "paraformer") if k in available_texts and available_texts[k].strip()]
        diff_spans: dict[str, list[dict[str, Any]]] = {}
        for k in ("notebooklm", "breeze", "paraformer"):
            txt = texts[k]
            peers = [available_texts[p] for p in peer_order if p != k]
            diff_spans[k] = _compute_diff_spans(txt, peers, normalizer) if txt else []

        slot_meta = {}
        for k in ("notebooklm", "breeze", "paraformer"):
            if k in unit.slots:
                s = unit.slots[k]
                slot_meta[k] = {
                    "text": s.text,
                    "start": s.start,
                    "end": s.end,
                    "timestamp_status": s.timestamp_status,
                    "alignment_confidence": s.alignment_confidence,
                }
            else:
                slot_meta[k] = {
                    "text": "",
                    "start": None,
                    "end": None,
                    "timestamp_status": "none",
                    "alignment_confidence": None,
                }

        items.append(
            {
                "unit_id": unit.unit_id,
                "start": unit.start,
                "end": unit.end,
                "timestamp_status": unit.timestamp_status,
                "alignment_confidence": unit.alignment_confidence,
                "agreement_category": category,
                "verification_status": verification_status,
                "needs_review": needs_review,
                "reasons": unique_reasons,
                "sources": slot_meta,
                "diff_spans": diff_spans,
                "glossary_matches": glossary_matches,
                "english_terms": all_en_tokens,
                "repetitions": repetitions_found,
                "gemini_analysis": None,  # Reserved for future opt-in Gemini integration
            }
        )

    return {
        "anchor_source": anchor_key,
        "pairwise_similarity": _pairwise_similarity(sources, normalizer),
        "summary": {
            "total_segments": len(items),
            "agreed_segments": category_counts["all_agree"],
            "needs_review_segments": needs_review_count,
            "glossary_hit_segments": glossary_hit_segments,
            "english_hit_segments": english_hit_segments,
            "category_counts": category_counts,
        },
        "items": items,
    }


def prepare_gemini_review_payload(item: dict[str, Any], audio_clip_available: bool = False) -> dict[str, Any]:
    """Future opt-in Gemini integration hook. Never calls API and never mutates original ASR."""
    return {
        "mode": "audio_assisted" if audio_clip_available else "text_only_comparison",
        "disclaimer": (
            "Text-only comparison, not audio verification; do not mark as verified without audio evidence."
            if not audio_clip_available
            else "Audio clip attached for assisted review; human confirmation still required."
        ),
        "unit_id": item["unit_id"],
        "sources": {k: v["text"] for k, v in item["sources"].items()},
        "glossary_matches": item["glossary_matches"],
        "reasons": item["reasons"],
        "allow_mutate_original": False,
        "auto_verify": False,
    }
