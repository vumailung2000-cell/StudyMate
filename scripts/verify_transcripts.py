"""CLI entrypoint for StudyMate Transcript Verification.

Compares NotebookLM, Breeze ASR, and (optional) Paraformer transcripts locally
and generates a 3-language (vi / en / zh-TW) HTML verification report + JSON/CSV.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.transcript_verification.aligner import TextNormalizer, align_sources
from scripts.transcript_verification.analyzer import analyze_alignment
from scripts.transcript_verification.loaders import (
    TranscriptSource,
    compute_sha256,
    load_glossary,
    load_transcript_source,
)
from scripts.transcript_verification.report_generator import (
    build_report_payload,
    create_unique_output_dir,
    write_verification_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="StudyMate Transcript Verification – Cross-check NotebookLM, Breeze ASR, and Paraformer."
    )
    parser.add_argument("--notebooklm", type=Path, help="Path to NotebookLM TXT transcript.")
    parser.add_argument("--breeze", type=Path, help="Path to Breeze ASR JSON or TXT transcript.")
    parser.add_argument("--paraformer", type=Path, help="Path to Paraformer TXT or JSON transcript (optional).")
    parser.add_argument("--glossary", type=Path, default=None, help="Path to course glossary JSON (optional).")
    parser.add_argument("--audio", type=Path, default=None, help="Path to lecture audio file for metadata only (optional).")
    parser.add_argument("--out-base", type=Path, default=PROJECT_ROOT / "verification_out", help="Base directory for output runs.")
    parser.add_argument("--run-prefix", default="powerbi", help="Prefix for new run subfolder (never overwrites).")
    parser.add_argument("--opencc", default=None, help="Override OpenCC config (defaults to app.config.OPENCC_CONFIG).")
    args = parser.parse_args()

    sources: dict[str, TranscriptSource] = {}
    if args.notebooklm:
        sources["notebooklm"] = load_transcript_source(args.notebooklm, "notebooklm", "NotebookLM")
    if args.breeze:
        sources["breeze"] = load_transcript_source(args.breeze, "breeze", "Breeze ASR")
    if args.paraformer:
        sources["paraformer"] = load_transcript_source(args.paraformer, "paraformer", "Paraformer")

    if len(sources) < 2:
        raise SystemExit("Please provide at least two transcript sources (e.g., --notebooklm and --breeze).")

    course_name, glossary_entries, glossary_sha = load_glossary(args.glossary) if args.glossary else ("", [], None)
    audio_sha = compute_sha256(args.audio) if (args.audio and args.audio.is_file()) else None

    normalizer = TextNormalizer(opencc_config=args.opencc)
    units, anchor_key = align_sources(sources, normalizer)
    analysis = analyze_alignment(units, sources, glossary_entries, normalizer, anchor_key)

    payload = build_report_payload(
        analysis=analysis,
        sources=sources,
        normalizer=normalizer,
        audio_file=args.audio,
        audio_sha256=audio_sha,
        course_name=course_name,
        glossary_path=args.glossary,
        glossary_sha256=glossary_sha,
    )

    out_dir = create_unique_output_dir(args.out_base, prefix=args.run_prefix)
    written = write_verification_outputs(out_dir, payload)

    s = analysis["summary"]
    print("\n=== STUDYMATE TRANSCRIPT VERIFICATION COMPLETED ===")
    print("Output folder:", out_dir)
    print("OpenCC config:", normalizer.opencc_config)
    print("Anchor source:", anchor_key)
    print(f"Total segments: {s['total_segments']} | Agreed: {s['agreed_segments']} | Needs review: {s['needs_review_segments']}")
    print("Pairwise similarity:", analysis["pairwise_similarity"])
    print("HTML report:", written["html"])
    print("Comparison JSON:", written["comparison_json"])
    print("Summary JSON:", written["summary_json"])
    print("Review CSV:", written["review_csv"])


if __name__ == "__main__":
    main()
