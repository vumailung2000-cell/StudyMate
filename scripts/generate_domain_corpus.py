"""Synthetic multi-domain lecture corpus generator (LLM + Edge-TTS).

Implements a cold-start domain corpus synthesis pipeline inspired by Zhang et al. (IEEE Access 2026):
1. Load domain glossary JSON (compatible with data/glossary_powerbi.json & data/glossary_database.json).
2. Generate natural Taiwan university lecture sentences via Gemini API (reusing app.llm_postprocess
   auto-fallback & timeout) or locally via --offline-mock for fast zero-quota tests.
3. Normalize to Taiwan Traditional Chinese via OpenCC("s2twp") and save:
   - reference_with_punct.txt
   - reference_raw.txt (punctuation stripped)
4. Synthesize speech with edge-tts (default zh-TW-HsiaoChenNeural) to synthetic_lecture.mp3 and
   convert to 16 kHz mono synthetic_lecture.wav (via ffmpeg or PyAV) for Breeze-ASR-25 evaluation.
5. Write manifest.json with metadata and embedded domain terms.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unicodedata
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from opencc import OpenCC

DEFAULT_VOICE = "zh-TW-HsiaoChenNeural"
PUNCT_CHARS = frozenset("，。、？！；：「」『』（）《》【】—…,.?!;:()[]\"' ")

MOCK_TEMPLATES = (
    "各位同學好，今天我們在{course}的課程中，先來認識{t1}與{t2}的基本概念。",
    "實務上在設計系統時，我們常會透過{t1}來確保資料結構清晰，同時搭配{t2}提升整體效率。",
    "請大家特別注意，如果忽略了{t1}的規範，系統在執行{t2}時就很容易出現異常。",
    "接下來我們看一個常見的範例：當我們需要進行{t1}，通常會先檢查{t2}是否設定正確。",
    "同學可以思考一下，為什麼教材強調{t1}與{t2}之間有這麼密切的關聯呢？",
    "在大型企業環境裡，工程師會運用{t1}來管理核心資料，並以{t2}避免潛在的效能瓶頸。",
    "總結剛剛的重點，掌握{t1}的原理之後，再來學習{t2}就會順暢許多。",
    "課後作業請大家試著動手實作{t1}，並觀察它對{t2}造成的實際影響。",
)


def load_glossary_file(glossary_path: Path) -> tuple[str, list[dict[str, Any]]]:
    if not glossary_path.is_file():
        raise FileNotFoundError(f"Glossary file not found: {glossary_path}")
    data = json.loads(glossary_path.read_text(encoding="utf-8-sig"))
    course_name = str(data.get("course_name") or glossary_path.stem).strip()
    terms = [t for t in (data.get("terms") or []) if isinstance(t, dict) and str(t.get("zh") or "").strip()]
    if not terms:
        raise ValueError(f"Glossary contains no valid terms: {glossary_path}")
    return course_name, terms


def generate_sentences_mock(
    course_name: str,
    terms: list[dict[str, Any]],
    num_sentences: int,
) -> list[str]:
    """Deterministic zero-quota lecture sentences embedding glossary terms."""
    term_names = [str(t["zh"]).strip() for t in terms if str(t.get("zh") or "").strip()]
    if not term_names:
        raise ValueError("No terms available for mock generation.")

    sentences: list[str] = []
    n_terms = len(term_names)
    for i in range(max(1, num_sentences)):
        t1 = term_names[(i * 2) % n_terms]
        t2 = term_names[(i * 2 + 1) % n_terms]
        tpl = MOCK_TEMPLATES[i % len(MOCK_TEMPLATES)]
        sentences.append(tpl.format(course=course_name, t1=t1, t2=t2))
    return sentences


def generate_sentences_llm(
    course_name: str,
    terms: list[dict[str, Any]],
    num_sentences: int,
) -> list[str]:
    """Generate natural Taiwan university lecture sentences using Gemini with auto-fallback."""
    from app.llm_postprocess import _get_gemini_client, call_gemini_json

    client, model_name = _get_gemini_client()
    term_list = "、".join(str(t["zh"]).strip() for t in terms[:40])
    prompt = f"""你是台灣大學「{course_name}」課程的授課教授。
請模擬真實課堂口語講授風格，撰寫剛好 {num_sentences} 句自然連貫的台灣繁體中文課堂講稿。

要求：
1. 盡可能自然地融入以下專業術語（每句至少包含 1～2 個術語，且不可使用簡體字）：
   {term_list}
2. 語氣貼近台灣大學講師口吻（例如「各位同學」、「我們來看一下」、「請注意」），每句附上完整台灣繁體標點符號（，。？！）。
3. 僅輸出合法 JSON，格式為：
{{
  "sentences": [
    "第一句課堂講稿。",
    "第二句課堂講稿。"
  ]
}}
"""
    data = call_gemini_json(client, model_name, prompt)
    raw_sentences = data.get("sentences") or []
    cleaned = [str(s).strip() for s in raw_sentences if str(s).strip()]
    if not cleaned:
        raise RuntimeError("Gemini returned empty sentences list.")
    return cleaned[:num_sentences]


def strip_punctuation(text: str) -> str:
    """Remove punctuation while preserving CJK characters, ASCII words, and single spaces."""
    out: list[str] = []
    for ch in text:
        if ch in {"\r", "\n"}:
            out.append("\n")
            continue
        if unicodedata.category(ch).startswith("P") or ch in "，。、？！；：「」『』（）《》【】—…":
            continue
        out.append(ch)
    lines = [" ".join(line.split()) for line in "".join(out).splitlines()]
    return "\n".join(line for line in lines if line)


def normalize_and_strip_punctuation(
    sentences: list[str],
    converter: OpenCC,
) -> tuple[str, str]:
    norm_sentences = [converter.convert(s).strip() for s in sentences if s and s.strip()]
    ref_with_punct = "\n".join(norm_sentences)
    ref_raw = strip_punctuation(ref_with_punct)
    return ref_with_punct, ref_raw


def find_present_terms(
    text: str,
    terms: list[dict[str, Any]],
    converter: OpenCC,
) -> list[str]:
    text_cf = converter.convert(text).casefold()
    found: list[str] = []
    for entry in terms:
        zh = converter.convert(str(entry.get("zh") or "").strip())
        if zh and zh.casefold() in text_cf and zh not in found:
            found.append(zh)
    return found


def synthesize_speech_mp3(
    text: str,
    out_mp3: Path,
    voice: str = DEFAULT_VOICE,
) -> Path:
    """Synthesize Traditional Chinese speech to MP3 via edge-tts."""
    import edge_tts

    out_mp3.parent.mkdir(parents=True, exist_ok=True)

    async def _run() -> None:
        communicate = edge_tts.Communicate(text=text, voice=voice)
        await communicate.save(str(out_mp3))

    asyncio.run(_run())
    return out_mp3


def convert_mp3_to_wav_16k_mono(mp3_path: Path, wav_path: Path) -> bool:
    """Convert MP3 to 16kHz mono PCM WAV for ASR evaluation using ffmpeg or PyAV."""
    if not mp3_path.is_file() or mp3_path.stat().st_size == 0:
        return False

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(mp3_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "wav",
            str(wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 0:
            return True

    # Fallback to PyAV (bundled with faster-whisper)
    try:
        import av
        import wave

        with av.open(str(mp3_path)) as container:
            resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
            chunks: list[bytes] = []
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().tobytes())
        if chunks:
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"".join(chunks))
            return True
    except Exception:
        return False
    return False


def generate_corpus(
    glossary_path: Path,
    out_dir: Path,
    num_sentences: int = 12,
    voice: str = DEFAULT_VOICE,
    offline_mock: bool = False,
) -> dict[str, Any]:
    course_name, terms = load_glossary_file(glossary_path)
    converter = OpenCC("s2twp")

    if offline_mock:
        sentences = generate_sentences_mock(course_name, terms, num_sentences)
    else:
        sentences = generate_sentences_llm(course_name, terms, num_sentences)

    ref_with_punct, ref_raw = normalize_and_strip_punctuation(sentences, converter)
    present_terms = find_present_terms(ref_with_punct, terms, converter)

    out_dir.mkdir(parents=True, exist_ok=True)
    punct_path = out_dir / "reference_with_punct.txt"
    raw_path = out_dir / "reference_raw.txt"
    mp3_path = out_dir / "synthetic_lecture.mp3"
    wav_path = out_dir / "synthetic_lecture.wav"
    manifest_path = out_dir / "manifest.json"

    punct_path.write_text(ref_with_punct, encoding="utf-8")
    raw_path.write_text(ref_raw, encoding="utf-8")

    synthesize_speech_mp3(ref_with_punct.replace("\n", " "), mp3_path, voice=voice)
    wav_created = convert_mp3_to_wav_16k_mono(mp3_path, wav_path)

    manifest: dict[str, Any] = {
        "course_name": converter.convert(course_name),
        "glossary_path": str(glossary_path),
        "mode": "offline_mock" if offline_mock else "gemini_llm",
        "voice": voice,
        "num_sentences": len([s for s in ref_with_punct.splitlines() if s.strip()]),
        "total_glossary_terms": len(terms),
        "terms_used_count": len(present_terms),
        "terms_used": present_terms,
        "files": {
            "reference_with_punct": punct_path.name,
            "reference_raw": raw_path.name,
            "audio_mp3": mp3_path.name,
            "audio_wav": wav_path.name if wav_created else None,
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic multi-domain lecture corpus (LLM + Edge-TTS)")
    parser.add_argument("--glossary", default="data/glossary_database.json", help="Path to domain glossary JSON")
    parser.add_argument("--out-dir", default="tmp_corpus", help="Output directory for generated corpus")
    parser.add_argument("--num-sentences", type=int, default=12, help="Number of lecture sentences to synthesize")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Edge-TTS voice name")
    parser.add_argument("--offline-mock", action="store_true", help="Use local templates instead of Gemini API")
    args = parser.parse_args()

    manifest = generate_corpus(
        glossary_path=Path(args.glossary),
        out_dir=Path(args.out_dir),
        num_sentences=args.num_sentences,
        voice=args.voice,
        offline_mock=args.offline_mock,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
