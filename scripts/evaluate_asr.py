"""Evaluate ASR hypotheses against a reference transcript: CER, Glossary Term Recall, and English Code-Switching Recall."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import OPENCC_CONFIG
from opencc import OpenCC
from rapidfuzz.distance import Levenshtein

ENGLISH_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+.-]*")


def make_normalizer(opencc_config: str, lowercase_ascii: bool = True):
    converter = OpenCC(opencc_config)

    def normalize_text(text: str) -> str:
        text = converter.convert(text or "")
        text = unicodedata.normalize("NFKC", text)
        chars: list[str] = []
        for ch in text:
            if ch.isspace() or unicodedata.category(ch).startswith("P"):
                continue
            if lowercase_ascii and "A" <= ch <= "Z":
                chars.append(ch.lower())
            else:
                chars.append(ch)
        return "".join(chars)

    return normalize_text


def read_hypothesis_text(path: Path) -> tuple[str, dict[str, Any]]:
    """Read hypothesis text from .txt or benchmark/enhanced .json, plus optional timing metadata."""
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".json":
        return content.strip(), {}

    data = json.loads(content)
    meta = {
        "beam_size": data.get("beam_size"),
        "load_sec": data.get("load_sec"),
        "inference_sec": data.get("inference_sec"),
        "rtf": data.get("rtf"),
        "speed_x": data.get("speed_x"),
        "peak_vram_mb": data.get("peak_vram_mb"),
        "delta_vram_mb": data.get("delta_vram_mb"),
    }
    for key in ("layer2_clean_text", "text_traditional", "traditional_text", "raw_text", "text"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), meta
    tr = data.get("transcript")
    if isinstance(tr, dict):
        for key in ("traditional_chinese", "raw"):
            val = tr.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip(), meta
    segs = data.get("segments") or []
    joined = "".join(str(s.get("text_clean") or s.get("text") or "") for s in segs if isinstance(s, dict))
    return joined.strip(), meta


def compute_term_recall(
    ref_norm: str,
    hyp_norm: str,
    glossary_terms: list[dict[str, Any]],
    normalize_fn,
) -> tuple[int, int, float]:
    """Count glossary concepts present in reference and how many are preserved in hypothesis (including aliases)."""
    ref_present = 0
    hyp_matched = 0
    for entry in glossary_terms:
        zh = str(entry.get("zh") or "").strip()
        if not zh:
            continue
        aliases = [str(a).strip() for a in (entry.get("aliases") or []) if str(a).strip()]
        forms_norm = [normalize_fn(f) for f in [zh] + aliases if normalize_fn(f)]
        if not forms_norm:
            continue
        if any(fn in ref_norm for fn in forms_norm):
            ref_present += 1
            if any(fn in hyp_norm for fn in forms_norm):
                hyp_matched += 1
    recall = (hyp_matched / ref_present * 100.0) if ref_present else 0.0
    return hyp_matched, ref_present, round(recall, 2)


def compute_english_recall(ref_raw: str, hyp_raw: str) -> tuple[int, int, float]:
    """Count distinct English words (>=2 letters) in reference and how many appear in hypothesis (case-insensitive)."""
    ref_words = {w.lower() for w in ENGLISH_WORD_RE.findall(ref_raw) if len(w) >= 2}
    hyp_words = {w.lower() for w in ENGLISH_WORD_RE.findall(hyp_raw) if len(w) >= 2}
    if not ref_words:
        return 0, 0, 0.0
    hit = len(ref_words & hyp_words)
    return hit, len(ref_words), round(hit / len(ref_words) * 100.0, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="StudyMate ASR Quantitative Evaluator (CER + Term & English Recall)")
    parser.add_argument("--ref", type=Path, default=PROJECT_ROOT / "results" / "reference_powerbi.txt")
    parser.add_argument(
        "--hyp",
        action="append",
        default=[],
        help="Cặp NAME=PATH tới file .txt hoặc .json cần chấm (có thể lặp nhiều lần).",
    )
    parser.add_argument("--glossary", type=Path, default=PROJECT_ROOT / "data" / "glossary_powerbi.json")
    parser.add_argument("--opencc", default=OPENCC_CONFIG, help="Cấu hình OpenCC (mặc định từ app.config.OPENCC_CONFIG)")
    parser.add_argument("--case-sensitive", action="store_true", help="Phân biệt chữ hoa/thường tiếng Anh khi tính CER")
    parser.add_argument("--out-dir", type=Path, default=None, help="Thư mục lưu báo cáo CSV/JSON/TXT (không ghi đè file cũ)")
    parser.add_argument("--out-prefix", default="asr_evaluation", help="Tiền tố tên file báo cáo trong --out-dir")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè file báo cáo nếu đã tồn tại")
    args = parser.parse_args()

    if args.hyp:
        model_files: dict[str, Path] = {}
        for spec in args.hyp:
            if "=" not in spec:
                raise ValueError(f"Định dạng --hyp phải là NAME=PATH, nhận được: {spec!r}")
            name, raw_p = spec.rsplit("=", 1)
            model_files[name.strip()] = Path(raw_p.strip())
    else:
        res_dir = PROJECT_ROOT / "results"
        model_files = {
            "Paraformer": res_dir / "paraformer_full_traditional.txt",
            "SenseVoice": res_dir / "sensevoice_traditional.txt",
            "Breeze ASR 25": res_dir / "breeze_asr25_raw.txt",
        }

    missing = [str(p) for p in [args.ref] + list(model_files.values()) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu file đầu vào:\n- " + "\n- ".join(missing))

    glossary_terms: list[dict[str, Any]] = []
    if args.glossary and args.glossary.is_file():
        glossary_terms = json.loads(args.glossary.read_text(encoding="utf-8-sig")).get("terms", [])

    normalize_fn = make_normalizer(args.opencc, lowercase_ascii=not args.case_sensitive)
    ref_raw = args.ref.read_text(encoding="utf-8-sig")
    reference = normalize_fn(ref_raw)
    if not reference:
        raise ValueError(f"Bản tham chiếu rỗng: {args.ref}")

    results: list[dict[str, Any]] = []
    for model_name, file_path in model_files.items():
        hyp_raw, meta = read_hypothesis_text(file_path)
        hypothesis = normalize_fn(hyp_raw)
        if len(hypothesis) < len(reference) * 0.5:
            raise ValueError(f"{model_name}: văn bản quá ngắn ({len(hypothesis)} vs {len(reference)} ký tự).")

        edit_distance = Levenshtein.distance(reference, hypothesis)
        ops = Levenshtein.editops(reference, hypothesis)
        subs = sum(op.tag == "replace" for op in ops)
        dels = sum(op.tag == "delete" for op in ops)
        ins = sum(op.tag == "insert" for op in ops)
        cer = edit_distance / len(reference)

        term_hit, term_total, term_recall = compute_term_recall(reference, hypothesis, glossary_terms, normalize_fn)
        en_hit, en_total, en_recall = compute_english_recall(ref_raw, hyp_raw)

        results.append(
            {
                "Model": model_name,
                "SourceFile": str(file_path),
                "BeamSize": meta.get("beam_size"),
                "LoadSec": meta.get("load_sec"),
                "InferenceSec": meta.get("inference_sec"),
                "RTF": meta.get("rtf"),
                "SpeedX": meta.get("speed_x"),
                "PeakVRAM_MB": meta.get("peak_vram_mb"),
                "ReferenceCharacters": len(reference),
                "HypothesisCharacters": len(hypothesis),
                "Substitutions": subs,
                "Deletions": dels,
                "Insertions": ins,
                "EditDistance": edit_distance,
                "CER": round(cer, 6),
                "CER_Percent": round(cer * 100, 2),
                "TermMatched": term_hit,
                "TermTotalInRef": term_total,
                "TermRecall_Percent": term_recall,
                "EnglishMatched": en_hit,
                "EnglishTotalInRef": en_total,
                "EnglishRecall_Percent": en_recall,
            }
        )

    results.sort(key=lambda item: item["CER"])

    print(f"\n=== KẾT QUẢ ĐÁNH GIÁ ASR (OpenCC={args.opencc}, lowercase_ascii={not args.case_sensitive}) ===")
    print(f"Bản đối chiếu: {args.ref.name} ({len(reference)} ký tự chuẩn hóa)")
    header = f"{'Hạng':<4} | {'Mô hình / Cấu hình':<32} | {'CER(%)':>7} | {'S/D/I':>13} | {'Term(%)':>8} | {'Eng(%)':>7} | {'RTF':>7} | {'VRAM':>8}"
    print(header)
    print("-" * len(header))
    for idx, r in enumerate(results, 1):
        sdi = f"{r['Substitutions']}/{r['Deletions']}/{r['Insertions']}"
        rtf_s = f"{r['RTF']:.4f}" if isinstance(r["RTF"], (int, float)) else "—"
        vram_s = f"{r['PeakVRAM_MB']}MB" if r["PeakVRAM_MB"] is not None else "—"
        print(
            f"{idx:<4} | {r['Model']:<32} | {r['CER_Percent']:>6.2f}% | {sdi:>13} | "
            f"{r['TermRecall_Percent']:>7.2f}% | {r['EnglishRecall_Percent']:>6.2f}% | {rtf_s:>7} | {vram_s:>8}"
        )

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        csv_file = args.out_dir / f"{args.out_prefix}.csv"
        json_file = args.out_dir / f"{args.out_prefix}.json"
        txt_file = args.out_dir / f"{args.out_prefix}.txt"
        for f in (csv_file, json_file, txt_file):
            if f.exists() and not args.overwrite:
                raise FileExistsError(f"File đã tồn tại: {f}. Dùng --overwrite hoặc đổi --out-prefix.")

        with csv_file.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

        json_file.write_text(
            json.dumps(
                {
                    "reference_file": str(args.ref),
                    "opencc_config": args.opencc,
                    "lowercase_ascii": not args.case_sensitive,
                    "reference_characters": len(reference),
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        txt_lines = [
            f"ASR EVALUATION REPORT (OpenCC={args.opencc}, lowercase_ascii={not args.case_sensitive})",
            f"Reference: {args.ref} ({len(reference)} chars)",
            "",
        ]
        for r in results:
            txt_lines.append(
                f"- {r['Model']}: CER={r['CER_Percent']:.2f}% (Edit={r['EditDistance']}, S={r['Substitutions']}, "
                f"D={r['Deletions']}, I={r['Insertions']}) | TermRecall={r['TermRecall_Percent']:.2f}% "
                f"({r['TermMatched']}/{r['TermTotalInRef']}) | EngRecall={r['EnglishRecall_Percent']:.2f}% "
                f"({r['EnglishMatched']}/{r['EnglishTotalInRef']}) | InferenceSec={r['InferenceSec']} | "
                f"RTF={r['RTF']} | PeakVRAM={r['PeakVRAM_MB']}"
            )
        txt_file.write_text("\n".join(txt_lines), encoding="utf-8")
        print(f"\nĐã lưu báo cáo vào: {args.out_dir}")


if __name__ == "__main__":
    main()
