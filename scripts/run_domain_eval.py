"""End-to-end multi-domain quantitative evaluation pipeline (Layer 1 ASR -> Layer 2 LLM -> CER/KER/Punct F1)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import sysconfig
import time
from typing import Any

# Configure Windows CUDA DLL paths before importing faster_whisper
_dll_handle = None
try:
    _site_packages = Path(sysconfig.get_paths()["purelib"])
    _torch_lib = _site_packages / "torch" / "lib"
    if _torch_lib.exists():
        os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            _dll_handle = os.add_dll_directory(str(_torch_lib))
except Exception as exc:
    print("CUDA DLL warning:", exc)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faster_whisper import WhisperModel
from opencc import OpenCC

from app.config import (
    ASR_BEAM_SIZE,
    ASR_CONDITION_ON_PREVIOUS_TEXT,
    ASR_LANGUAGE,
    ASR_TASK,
    MODEL_DIR,
)
from app.llm_postprocess import enhance_transcript, load_glossary
from scripts.evaluate_cer import (
    evaluate_layer1_vs_layer2,
    format_markdown_report,
    write_evaluation_reports,
)


def run_layer1_asr(audio_path: Path) -> tuple[list[dict[str, Any]], float, float]:
    """Run Breeze-ASR-25 (CUDA INT8 + VAD + OpenCC s2tw) on an audio file."""
    if not MODEL_DIR.exists():
        raise RuntimeError(f"ASR model directory not found: {MODEL_DIR}")

    print(f"[Layer 1 ASR] Loading Breeze-ASR-25 from {MODEL_DIR} (cuda, int8)...")
    asr_model = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="int8")
    converter = OpenCC("s2tw")

    t0 = time.perf_counter()
    segments_gen, info = asr_model.transcribe(
        str(audio_path),
        language=ASR_LANGUAGE,
        task=ASR_TASK,
        beam_size=ASR_BEAM_SIZE,
        vad_filter=True,
        condition_on_previous_text=ASR_CONDITION_ON_PREVIOUS_TEXT,
    )

    segments: list[dict[str, Any]] = []
    for seg in segments_gen:
        text = converter.convert(seg.text.strip())
        if not text:
            continue
        segments.append(
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": text,
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    duration = round(float(info.duration), 2)
    print(f"[Layer 1 ASR] Done in {elapsed}s ({len(segments)} segments, audio {duration}s).")
    return segments, elapsed, duration


def run_domain_evaluation(
    audio_path: Path,
    ref_path: Path,
    glossary_path: Path,
    out_json: Path,
    out_md: Path,
    out_csv: Path,
    opencc_config: str = "s2twp",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Layer 1 ASR, Layer 2 LLM post-processing with custom glossary, and Layer 1 vs Layer 2 evaluation."""
    for label, path in [("audio", audio_path), ("reference", ref_path), ("glossary", glossary_path)]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} file: {path}")

    segments, asr_seconds, audio_duration = run_layer1_asr(audio_path)

    print(f"[Layer 2 LLM] Enhancing transcript with glossary: {glossary_path}...")
    enhanced = enhance_transcript(segments=segments, glossary_path=glossary_path)
    enhanced["asr_model"] = "Breeze-ASR-25 (cuda, int8)"
    enhanced["asr_seconds"] = asr_seconds
    enhanced["audio_duration_seconds"] = audio_duration
    enhanced["audio_file"] = str(audio_path)
    enhanced["glossary_file"] = str(glossary_path)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(enhanced, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Layer 2 LLM] Saved intermediate JSON: {out_json}")

    ref_text = ref_path.read_text(encoding="utf-8-sig")
    glossary_terms = list(load_glossary(glossary_path).get("terms", []))

    rows, summary = evaluate_layer1_vs_layer2(
        ref_text=ref_text,
        layer1_text=str(enhanced.get("layer1_raw_text") or "").strip(),
        layer2_text=str(enhanced.get("layer2_clean_text") or "").strip(),
        glossary_terms=glossary_terms,
        opencc_config=opencc_config,
    )
    write_evaluation_reports(rows, summary, out_md, out_csv, ref_name=ref_path.name)
    return rows, summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="StudyMate Multi-Domain End-to-End Evaluation")
    parser.add_argument("--audio", type=Path, required=True, help="Path to input WAV/audio file")
    parser.add_argument("--ref", type=Path, required=True, help="Path to ground-truth transcript with punctuation")
    parser.add_argument("--glossary", type=Path, required=True, help="Path to domain glossary JSON")
    parser.add_argument("--out-json", type=Path, required=True, help="Output path for Layer 1+2 enhanced JSON")
    parser.add_argument("--out-md", type=Path, required=True, help="Output path for Markdown evaluation report")
    parser.add_argument("--out-csv", type=Path, required=True, help="Output path for CSV evaluation report")
    parser.add_argument("--opencc", default="s2twp", help="OpenCC config for evaluation alignment (default: s2twp)")
    args = parser.parse_args()

    rows, summary = run_domain_evaluation(
        audio_path=args.audio,
        ref_path=args.ref,
        glossary_path=args.glossary,
        out_json=args.out_json,
        out_md=args.out_md,
        out_csv=args.out_csv,
        opencc_config=args.opencc,
    )

    print()
    print(format_markdown_report(rows, summary, args.ref.name))
    print(f"Saved Markdown: {args.out_md}")
    print(f"Saved CSV     : {args.out_csv}")


if __name__ == "__main__":
    main()
