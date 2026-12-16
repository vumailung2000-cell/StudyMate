"""Quantitative thesis evaluation comparing Layer 1 (Raw ASR) vs Layer 2 (Gemini + Glossary) against Ground Truth.

Metrics computed:
1. CER (Character Error Rate) & S/D/I breakdown + relative CER reduction.
2. MER (Mixed Error Rate: CJK characters + English/numeric words) for Mandarin–English code-switching.
3. Punctuation Recovery Rate (Boundary-aligned Precision, Recall, F1, and total clause punctuation count).
4. Domain Term Accuracy (Canonical concept accuracy & occurrence accuracy against course glossary).
5. KER (Keyword Error Rate % = (S_kw + D_kw + I_kw) / N_kw * 100%) & relative error rate reduction (RERR %), following Zhang et al. (IEEE Access 2026).

Outputs both Markdown (.md) and CSV (.csv) tables ready for Master's thesis chapters.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import unicodedata
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from opencc import OpenCC
from rapidfuzz.distance import Levenshtein

CLAUSE_PUNCT = frozenset("，。、？！；：,.?!;:")


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def tokenize_for_mer(text: str, converter: OpenCC) -> list[str]:
    """Tokenize Mandarin-English code-switched text for MER: CJK by character, English/numbers by word."""
    converted = converter.convert(text or "")
    nfkc = unicodedata.normalize("NFKC", converted)

    tokens: list[str] = []
    word_buf: list[str] = []

    def _flush_word() -> None:
        if word_buf:
            tokens.append("".join(word_buf).lower())
            word_buf.clear()

    for ch in nfkc:
        if ch.isspace() or ch in CLAUSE_PUNCT or unicodedata.category(ch).startswith("P"):
            _flush_word()
            continue
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            word_buf.append(ch)
            continue
        _flush_word()
        if _is_cjk(ch) or not unicodedata.category(ch).startswith("C"):
            tokens.append(ch)

    _flush_word()
    return tokens


def compute_mixed_error_rate(
    ref_text: str,
    hyp_text: str,
    converter: OpenCC,
) -> dict[str, Any]:
    """Compute MER = (S + D + I) / N * 100% over mixed CJK-character and English-word tokens."""
    ref_tokens = tokenize_for_mer(ref_text, converter)
    hyp_tokens = tokenize_for_mer(hyp_text, converter)
    if not ref_tokens:
        return {
            "mer_ref_tokens": 0,
            "mer_hyp_tokens": len(hyp_tokens),
            "mer_substitutions": 0,
            "mer_deletions": 0,
            "mer_insertions": len(hyp_tokens),
            "mer_edit_distance": len(hyp_tokens),
            "mer_percent": 0.0,
        }

    dist = Levenshtein.distance(ref_tokens, hyp_tokens)
    ops = Levenshtein.editops(ref_tokens, hyp_tokens)
    subs = sum(op.tag == "replace" for op in ops)
    dels = sum(op.tag == "delete" for op in ops)
    ins = sum(op.tag == "insert" for op in ops)
    mer_pct = round((dist / len(ref_tokens)) * 100.0, 2)
    return {
        "mer_ref_tokens": len(ref_tokens),
        "mer_hyp_tokens": len(hyp_tokens),
        "mer_substitutions": subs,
        "mer_deletions": dels,
        "mer_insertions": ins,
        "mer_edit_distance": dist,
        "mer_percent": mer_pct,
    }


def extract_chars_and_punct_boundaries(
    text: str,
    converter: OpenCC,
    cjk_space_as_clause_break: bool = False,
) -> tuple[str, list[bool], int]:
    """Normalize characters while tracking clause-break boundaries after each character.

    When cjk_space_as_clause_break=True (useful for subtitle-style Chinese references that
    separate spoken clauses with spaces between CJK characters instead of commas/periods),
    whitespace directly between two CJK characters is also counted as a reference clause break.
    """
    converted = converter.convert(text or "")
    nfkc = unicodedata.normalize("NFKC", converted)

    chars: list[str] = []
    punct_after: list[bool] = []
    total_clause_breaks = 0
    pending_space = False

    for ch in nfkc:
        if ch.isspace():
            pending_space = True
            continue
        if ch in CLAUSE_PUNCT:
            total_clause_breaks += 1
            pending_space = False
            if punct_after:
                punct_after[-1] = True
            continue
        if unicodedata.category(ch).startswith("P"):
            continue

        if pending_space and cjk_space_as_clause_break and chars and _is_cjk(chars[-1]) and _is_cjk(ch):
            if not punct_after[-1]:
                punct_after[-1] = True
                total_clause_breaks += 1
        pending_space = False

        chars.append(ch.lower() if "A" <= ch <= "Z" else ch)
        punct_after.append(False)

    return "".join(chars), punct_after, total_clause_breaks


def compute_punctuation_metrics(
    ref_chars: str,
    ref_punct: list[bool],
    hyp_chars: str,
    hyp_punct: list[bool],
) -> dict[str, Any]:
    """Compute boundary-aligned punctuation Precision, Recall, and F1."""
    ref_boundaries = sum(ref_punct)
    hyp_boundaries = sum(hyp_punct)

    if ref_boundaries == 0:
        return {
            "ref_punct_boundaries": 0,
            "hyp_punct_boundaries": hyp_boundaries,
            "matched_punct_boundaries": 0,
            "punct_recall_percent": 100.0 if hyp_boundaries == 0 else 0.0,
            "punct_precision_percent": 100.0 if hyp_boundaries == 0 else 0.0,
            "punct_f1_percent": 100.0 if hyp_boundaries == 0 else 0.0,
        }

    # Map each ref character index to aligned hyp character index via Levenshtein opcodes
    ref_to_hyp: dict[int, int] = {}
    for op in Levenshtein.opcodes(ref_chars, hyp_chars):
        if op.tag == "equal":
            for offset in range(op.src_end - op.src_start):
                ref_to_hyp[op.src_start + offset] = op.dest_start + offset
        elif op.tag == "replace":
            span = min(op.src_end - op.src_start, op.dest_end - op.dest_start)
            for offset in range(span):
                ref_to_hyp[op.src_start + offset] = op.dest_start + offset

    matched = 0
    for r_idx, has_p in enumerate(ref_punct):
        if not has_p:
            continue
        h_idx = ref_to_hyp.get(r_idx)
        if h_idx is not None and 0 <= h_idx < len(hyp_punct) and hyp_punct[h_idx]:
            matched += 1

    recall = (matched / ref_boundaries) * 100.0
    precision = (matched / hyp_boundaries * 100.0) if hyp_boundaries > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "ref_punct_boundaries": ref_boundaries,
        "hyp_punct_boundaries": hyp_boundaries,
        "matched_punct_boundaries": matched,
        "punct_recall_percent": round(recall, 2),
        "punct_precision_percent": round(precision, 2),
        "punct_f1_percent": round(f1, 2),
    }


def compute_domain_term_accuracy(
    ref_chars: str,
    hyp_chars: str,
    glossary_terms: list[dict[str, Any]],
    converter: OpenCC,
) -> dict[str, Any]:
    """Compute canonical domain term concept accuracy and occurrence recall."""
    ref_concepts = 0
    hyp_concepts = 0
    ref_occurrences = 0
    hyp_matched_occurrences = 0

    for entry in glossary_terms:
        zh = str(entry.get("zh") or "").strip()
        if not zh:
            continue
        norm_term, _, _ = extract_chars_and_punct_boundaries(zh, converter)
        if not norm_term:
            continue

        # Also check aliases in reference so terms spoken via alias in ground truth are tracked
        aliases = [str(a).strip() for a in (entry.get("aliases") or []) if str(a).strip()]
        alias_norms = [extract_chars_and_punct_boundaries(a, converter)[0] for a in aliases]
        alias_norms = [a for a in alias_norms if a]

        ref_count = ref_chars.count(norm_term) + sum(ref_chars.count(a) for a in alias_norms)
        if ref_count > 0:
            ref_concepts += 1
            ref_occurrences += ref_count
            # Canonical accuracy requires the standardized canonical term in hypothesis
            hyp_count = hyp_chars.count(norm_term)
            if hyp_count > 0:
                hyp_concepts += 1
            hyp_matched_occurrences += min(ref_count, hyp_count)

    concept_acc = (hyp_concepts / ref_concepts * 100.0) if ref_concepts > 0 else 0.0
    occ_acc = (hyp_matched_occurrences / ref_occurrences * 100.0) if ref_occurrences > 0 else 0.0
    return {
        "ref_term_concepts": ref_concepts,
        "matched_term_concepts": hyp_concepts,
        "term_concept_accuracy_percent": round(concept_acc, 2),
        "ref_term_occurrences": ref_occurrences,
        "matched_term_occurrences": hyp_matched_occurrences,
        "term_occurrence_accuracy_percent": round(occ_acc, 2),
    }


def _find_keyword_spans(
    text: str,
    surface_to_canonical: list[tuple[str, str]],
) -> list[tuple[int, int, str]]:
    """Greedy longest-match-first scan returning non-overlapping (start, end, canonical) spans."""
    spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for surface, canonical in surface_to_canonical:
            if text.startswith(surface, i):
                spans.append((i, i + len(surface), canonical))
                i += len(surface)
                matched = True
                break
        if not matched:
            i += 1
    return spans


def compute_keyword_error_rate(
    ref_chars: str,
    hyp_chars: str,
    glossary_terms: list[dict[str, Any]],
    converter: OpenCC,
) -> dict[str, Any]:
    """Compute KER = (S_kw + D_kw + I_kw) / N_kw * 100% (Zhang et al., IEEE Access 2026)."""
    ref_patterns: list[tuple[str, str]] = []
    hyp_patterns: list[tuple[str, str]] = []
    seen_ref: set[str] = set()
    seen_hyp: set[str] = set()

    for entry in glossary_terms:
        zh = str(entry.get("zh") or "").strip()
        if not zh:
            continue
        canonical, _, _ = extract_chars_and_punct_boundaries(zh, converter)
        if not canonical:
            continue
        if canonical not in seen_ref:
            ref_patterns.append((canonical, canonical))
            seen_ref.add(canonical)
        if canonical not in seen_hyp:
            hyp_patterns.append((canonical, canonical))
            seen_hyp.add(canonical)
        for alias in entry.get("aliases") or []:
            alias_norm, _, _ = extract_chars_and_punct_boundaries(str(alias).strip(), converter)
            if alias_norm and alias_norm not in seen_ref:
                ref_patterns.append((alias_norm, canonical))
                seen_ref.add(alias_norm)

    ref_patterns.sort(key=lambda item: len(item[0]), reverse=True)
    hyp_patterns.sort(key=lambda item: len(item[0]), reverse=True)

    ref_spans = _find_keyword_spans(ref_chars, ref_patterns)
    hyp_spans = _find_keyword_spans(hyp_chars, hyp_patterns)
    n_kw = len(ref_spans)

    opcodes = Levenshtein.opcodes(ref_chars, hyp_chars)
    s_kw = 0
    d_kw = 0
    aligned_hyp_intervals: list[tuple[int, int]] = []

    for r_start, r_end, canonical in ref_spans:
        h_min: int | None = None
        h_max: int | None = None
        for op in opcodes:
            if op.src_end <= r_start or op.src_start >= r_end:
                continue
            if op.tag == "equal":
                ov_s = max(r_start, op.src_start)
                ov_e = min(r_end, op.src_end)
                hs = op.dest_start + (ov_s - op.src_start)
                he = op.dest_start + (ov_e - op.src_start)
            elif op.tag == "replace":
                hs, he = op.dest_start, op.dest_end
            else:
                continue
            if he > hs:
                h_min = hs if h_min is None else min(h_min, hs)
                h_max = he if h_max is None else max(h_max, he)

        if h_min is None or h_max is None:
            d_kw += 1
        else:
            aligned_hyp_intervals.append((h_min, h_max))
            if hyp_chars[h_min:h_max] != canonical:
                s_kw += 1

    i_kw = sum(
        1
        for hs, he, _ in hyp_spans
        if not any(hs < ah_e and he > ah_s for ah_s, ah_e in aligned_hyp_intervals)
    )

    ker_pct = round(((s_kw + d_kw + i_kw) / n_kw) * 100.0, 2) if n_kw > 0 else 0.0
    return {
        "ker_ref_keywords": n_kw,
        "ker_substitutions": s_kw,
        "ker_deletions": d_kw,
        "ker_insertions": i_kw,
        "ker_percent": ker_pct,
    }


def evaluate_single_layer(
    label: str,
    ref_text: str,
    hyp_text: str,
    glossary_terms: list[dict[str, Any]],
    opencc_config: str = "s2twp",
    ref_cjk_space_breaks: bool = True,
) -> dict[str, Any]:
    """Compute CER, Punctuation Recovery, and Domain Term Accuracy for one transcript layer."""
    converter = OpenCC(opencc_config)
    ref_chars, ref_punct, ref_raw_punct_total = extract_chars_and_punct_boundaries(
        ref_text, converter, cjk_space_as_clause_break=ref_cjk_space_breaks
    )
    hyp_chars, hyp_punct, hyp_raw_punct_total = extract_chars_and_punct_boundaries(
        hyp_text, converter, cjk_space_as_clause_break=False
    )

    if not ref_chars:
        raise ValueError("Ground truth text is empty after normalization.")

    edit_dist = Levenshtein.distance(ref_chars, hyp_chars)
    ops = Levenshtein.editops(ref_chars, hyp_chars)
    subs = sum(op.tag == "replace" for op in ops)
    dels = sum(op.tag == "delete" for op in ops)
    ins = sum(op.tag == "insert" for op in ops)
    cer_pct = round((edit_dist / len(ref_chars)) * 100.0, 2)

    punct = compute_punctuation_metrics(ref_chars, ref_punct, hyp_chars, hyp_punct)
    terms = compute_domain_term_accuracy(ref_chars, hyp_chars, glossary_terms, converter)
    ker = compute_keyword_error_rate(ref_chars, hyp_chars, glossary_terms, converter)
    mer = compute_mixed_error_rate(ref_text, hyp_text, converter)

    return {
        "Layer": label,
        "ReferenceChars": len(ref_chars),
        "HypothesisChars": len(hyp_chars),
        "Substitutions": subs,
        "Deletions": dels,
        "Insertions": ins,
        "EditDistance": edit_dist,
        "CER_Percent": cer_pct,
        "MER_RefTokens": mer["mer_ref_tokens"],
        "MER_HypTokens": mer["mer_hyp_tokens"],
        "MER_Substitutions": mer["mer_substitutions"],
        "MER_Deletions": mer["mer_deletions"],
        "MER_Insertions": mer["mer_insertions"],
        "MER_Percent": mer["mer_percent"],
        "RefClausePunct": ref_raw_punct_total,
        "HypClausePunct": hyp_raw_punct_total,
        "PunctRecall_Percent": punct["punct_recall_percent"],
        "PunctPrecision_Percent": punct["punct_precision_percent"],
        "PunctF1_Percent": punct["punct_f1_percent"],
        "KER_RefKeywords": ker["ker_ref_keywords"],
        "KER_Substitutions": ker["ker_substitutions"],
        "KER_Deletions": ker["ker_deletions"],
        "KER_Insertions": ker["ker_insertions"],
        "KER_Percent": ker["ker_percent"],
        "MatchedTermConcepts": terms["matched_term_concepts"],
        "RefTermConcepts": terms["ref_term_concepts"],
        "DomainTermAccuracy_Percent": terms["term_concept_accuracy_percent"],
        "MatchedTermOccurrences": terms["matched_term_occurrences"],
        "RefTermOccurrences": terms["ref_term_occurrences"],
        "TermOccurrenceAccuracy_Percent": terms["term_occurrence_accuracy_percent"],
    }


def evaluate_layer1_vs_layer2(
    ref_text: str,
    layer1_text: str,
    layer2_text: str,
    glossary_terms: list[dict[str, Any]],
    opencc_config: str = "s2twp",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate Layer 1 (Raw ASR) and Layer 2 (Gemini + Glossary) and summarize deltas."""
    r1 = evaluate_single_layer("Layer 1: Raw ASR (Breeze INT8)", ref_text, layer1_text, glossary_terms, opencc_config)
    r2 = evaluate_single_layer(
        "Layer 2: Gemini + Glossary Normalized", ref_text, layer2_text, glossary_terms, opencc_config
    )

    rel_cer_reduction = (
        round(((r1["CER_Percent"] - r2["CER_Percent"]) / r1["CER_Percent"]) * 100.0, 2)
        if r1["CER_Percent"] > 0
        else 0.0
    )
    rel_mer_reduction = (
        round(((r1["MER_Percent"] - r2["MER_Percent"]) / r1["MER_Percent"]) * 100.0, 2)
        if r1["MER_Percent"] > 0
        else 0.0
    )
    ker_rerr = (
        round(((r1["KER_Percent"] - r2["KER_Percent"]) / r1["KER_Percent"]) * 100.0, 2)
        if r1["KER_Percent"] > 0
        else 0.0
    )
    summary = {
        "opencc_config": opencc_config,
        "cer_abs_delta_percent": round(r2["CER_Percent"] - r1["CER_Percent"], 2),
        "cer_relative_reduction_percent": rel_cer_reduction,
        "mer_abs_delta_percent": round(r2["MER_Percent"] - r1["MER_Percent"], 2),
        "mer_relative_reduction_percent": rel_mer_reduction,
        "ker_abs_delta_percent": round(r2["KER_Percent"] - r1["KER_Percent"], 2),
        "ker_rerr_percent": ker_rerr,
        "punct_recall_gain_percent": round(r2["PunctRecall_Percent"] - r1["PunctRecall_Percent"], 2),
        "punct_f1_gain_percent": round(r2["PunctF1_Percent"] - r1["PunctF1_Percent"], 2),
        "domain_term_accuracy_gain_percent": round(
            r2["DomainTermAccuracy_Percent"] - r1["DomainTermAccuracy_Percent"], 2
        ),
    }
    return [r1, r2], summary


def format_markdown_report(rows: list[dict[str, Any]], summary: dict[str, Any], ref_name: str) -> str:
    lines = [
        "# Báo cáo Đánh giá Định lượng Hậu xử lý 3 Lớp (StudyMate Thesis Evaluation)",
        "",
        f"- **Bản chuẩn (Ground Truth):** `{ref_name}` (`{rows[0]['ReferenceChars']}` ký tự chuẩn hóa, `{rows[0]['RefClausePunct']}` dấu câu, `{rows[0]['KER_RefKeywords']}` lượt thuật ngữ chuyên ngành)",
        f"- **Chuẩn hóa OpenCC khi đối chiếu:** `{summary['opencc_config']}`",
        "",
        "| Phiên bản Transcript | CER (%) | MER (%) | S / D / I | Dấu câu (Hyp/Ref) | Khôi phục dấu câu Recall (%) | Punctuation F1 (%) | KER (%) | S_kw / D_kw / I_kw | Domain Term Accuracy (%) | Term Occurrence (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        sdi = f"{r['Substitutions']} / {r['Deletions']} / {r['Insertions']}"
        p_cnt = f"{r['HypClausePunct']} / {r['RefClausePunct']}"
        kw_sdi = f"{r['KER_Substitutions']} / {r['KER_Deletions']} / {r['KER_Insertions']}"
        t_con = f"{r['DomainTermAccuracy_Percent']:.2f}% ({r['MatchedTermConcepts']}/{r['RefTermConcepts']})"
        t_occ = f"{r['TermOccurrenceAccuracy_Percent']:.2f}% ({r['MatchedTermOccurrences']}/{r['RefTermOccurrences']})"
        lines.append(
            f"| **{r['Layer']}** | **{r['CER_Percent']:.2f}%** | **{r['MER_Percent']:.2f}%** | {sdi} | {p_cnt} | "
            f"{r['PunctRecall_Percent']:.2f}% | {r['PunctF1_Percent']:.2f}% | "
            f"**{r['KER_Percent']:.2f}%** | {kw_sdi} | {t_con} | {t_occ} |"
        )

    lines.extend(
        [
            "",
            "## Tổng hợp mức cải thiện từ Lớp 1 → Lớp 2",
            f"- **Giảm CER tương đối (RERR):** `{summary['cer_relative_reduction_percent']:+.2f}%` (thay đổi tuyệt đối `{summary['cer_abs_delta_percent']:+.2f}%`)",
            f"- **Giảm MER tương đối (RERR của MER):** `{summary['mer_relative_reduction_percent']:+.2f}%` (thay đổi tuyệt đối `{summary['mer_abs_delta_percent']:+.2f}%`)",
            f"- **Giảm KER tương đối (RERR của KER):** `{summary['ker_rerr_percent']:+.2f}%` (thay đổi tuyệt đối `{summary['ker_abs_delta_percent']:+.2f}%`, theo Zhang et al., IEEE Access 2026)",
            f"- **Tăng tỷ lệ khôi phục dấu câu (Recall):** `+{summary['punct_recall_gain_percent']:.2f}%` (`F1 +{summary['punct_f1_gain_percent']:.2f}%`)",
            f"- **Tăng độ chính xác thuật ngữ chuẩn (Domain Term Accuracy):** `{summary['domain_term_accuracy_gain_percent']:+.2f}%`",
            "",
        ]
    )
    return "\n".join(lines)


def write_evaluation_reports(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    out_md: Path,
    out_csv: Path,
    ref_name: str = "reference_powerbi.txt",
) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    out_md.write_text(format_markdown_report(rows, summary, ref_name), encoding="utf-8")

    summary_row = {
        "Layer": "Summary: RERR / Gain (Layer 1 -> Layer 2)",
        "CER_Percent": f"RERR {summary['cer_relative_reduction_percent']:+.2f}%",
        "MER_Percent": f"RERR {summary['mer_relative_reduction_percent']:+.2f}%",
        "PunctF1_Percent": f"{summary['punct_f1_gain_percent']:+.2f}%",
        "KER_Percent": f"RERR {summary['ker_rerr_percent']:+.2f}%",
        "DomainTermAccuracy_Percent": f"{summary['domain_term_accuracy_gain_percent']:+.2f}%",
    }
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(summary_row)


def _load_text_source(path: Path, field: str | None = None) -> str:
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".json":
        return raw.strip()
    data = json.loads(raw)
    if field and isinstance(data.get(field), str):
        return data[field].strip()
    for key in ("layer2_clean_text", "text_traditional", "traditional_text", "layer1_raw_text", "raw_text"):
        if isinstance(data.get(key), str) and data[key].strip():
            return data[key].strip()
    segs = data.get("segments") or []
    return "".join(str(s.get("text_clean") or s.get("text") or "") for s in segs if isinstance(s, dict)).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="StudyMate Layer 1 vs Layer 2 Quantitative Evaluator")
    parser.add_argument("--ref", type=Path, default=PROJECT_ROOT / "results" / "reference_powerbi.txt")
    parser.add_argument(
        "--enhanced-json",
        type=Path,
        default=PROJECT_ROOT / "benchmark_out" / "breeze_int8_enhanced.json",
        help="File JSON hậu kỳ 3 lớp chứa cả layer1_raw_text và layer2_clean_text",
    )
    parser.add_argument("--layer1", type=Path, default=None, help="File TXT/JSON riêng cho Lớp 1 (tùy chọn)")
    parser.add_argument("--layer2", type=Path, default=None, help="File TXT/JSON riêng cho Lớp 2 (tùy chọn)")
    parser.add_argument("--glossary", type=Path, default=PROJECT_ROOT / "data" / "glossary_powerbi.json")
    parser.add_argument("--opencc", default="s2twp", help="Cấu hình OpenCC khi đối chiếu (mặc định: s2twp)")
    parser.add_argument(
        "--out-md",
        type=Path,
        default=PROJECT_ROOT / "benchmark_out" / "thesis_layer1_vs_layer2_eval.md",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "benchmark_out" / "thesis_layer1_vs_layer2_eval.csv",
    )
    args = parser.parse_args()

    if not args.ref.is_file():
        raise FileNotFoundError(f"Không tìm thấy bản chuẩn: {args.ref}")

    ref_text = args.ref.read_text(encoding="utf-8-sig")

    if args.layer1 and args.layer2:
        l1_text = _load_text_source(args.layer1, field="layer1_raw_text")
        l2_text = _load_text_source(args.layer2, field="layer2_clean_text")
    else:
        if not args.enhanced_json.is_file():
            raise FileNotFoundError(f"Không tìm thấy file hậu kỳ 3 lớp: {args.enhanced_json}")
        enh_data = json.loads(args.enhanced_json.read_text(encoding="utf-8-sig"))
        l1_text = str(enh_data.get("layer1_raw_text") or "").strip()
        l2_text = str(enh_data.get("layer2_clean_text") or "").strip()

    glossary_terms: list[dict[str, Any]] = []
    if args.glossary and args.glossary.is_file():
        glossary_terms = json.loads(args.glossary.read_text(encoding="utf-8-sig")).get("terms", [])

    rows, summary = evaluate_layer1_vs_layer2(ref_text, l1_text, l2_text, glossary_terms, args.opencc)
    write_evaluation_reports(rows, summary, args.out_md, args.out_csv, ref_name=args.ref.name)

    print(format_markdown_report(rows, summary, args.ref.name))
    print(f"Đã xuất Markdown: {args.out_md}")
    print(f"Đã xuất CSV     : {args.out_csv}")


if __name__ == "__main__":
    main()
