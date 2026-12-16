"""Unit tests for multi-domain synthetic lecture corpus generator (LLM + Edge-TTS)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from opencc import OpenCC

from scripts import generate_domain_corpus as gdc


def _fake_tts_mp3(text: str, out_mp3: Path, voice: str = gdc.DEFAULT_VOICE) -> Path:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    out_mp3.write_bytes(b"ID3FAKE_MP3_BYTES_" + text[:16].encode("utf-8"))
    return out_mp3


def _fake_mp3_to_wav(mp3_path: Path, wav_path: Path) -> bool:
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return True


class DomainCorpusGeneratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="studymate_corpus_test_"))
        self.db_glossary = PROJECT_ROOT / "data" / "glossary_database.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_database_glossary_schema_and_terms(self) -> None:
        course_name, terms = gdc.load_glossary_file(self.db_glossary)
        self.assertIn("資料庫", course_name)
        self.assertGreaterEqual(len(terms), 18)

        zh_set = {t["zh"] for t in terms}
        for required in (
            "正規化",
            "主鍵",
            "外鍵",
            "關聯式資料庫",
            "交易處理",
            "索引",
            "死結",
            "預存程序",
            "觸發程序",
            "視觀表",
            "併發控制",
        ):
            self.assertIn(required, zh_set)

        for entry in terms:
            self.assertTrue(entry.get("zh"))
            self.assertTrue(entry.get("en"))
            self.assertTrue(entry.get("pinyin"))
            self.assertTrue(entry.get("vi"))
            self.assertIsInstance(entry.get("aliases"), list)

    def test_opencc_normalization_and_punctuation_stripping(self) -> None:
        conv = OpenCC("s2twp")
        ref_punct, ref_raw = gdc.normalize_and_strip_punctuation(
            ["今天学习数据库与软件优化，请记住主键和外键！"],
            conv,
        )
        self.assertIn("資料庫", ref_punct)
        self.assertIn("軟體", ref_punct)
        self.assertIn("，", ref_punct)
        self.assertIn("！", ref_punct)
        for p in ("，", "。", "、", "？", "！", ",", ".", "?", "!"):
            self.assertNotIn(p, ref_raw)
        self.assertIn("資料庫", ref_raw)

    def test_offline_mock_corpus_generation_with_mocked_tts(self) -> None:
        out_dir = self.tmp / "db_corpus"
        with (
            patch.object(gdc, "synthesize_speech_mp3", side_effect=_fake_tts_mp3),
            patch.object(gdc, "convert_mp3_to_wav_16k_mono", side_effect=_fake_mp3_to_wav),
        ):
            manifest = gdc.generate_corpus(
                glossary_path=self.db_glossary,
                out_dir=out_dir,
                num_sentences=10,
                voice="zh-TW-HsiaoChenNeural",
                offline_mock=True,
            )

        self.assertEqual(manifest["mode"], "offline_mock")
        self.assertEqual(manifest["num_sentences"], 10)
        self.assertEqual(manifest["voice"], "zh-TW-HsiaoChenNeural")
        self.assertGreaterEqual(manifest["terms_used_count"], 10)

        punct_file = out_dir / "reference_with_punct.txt"
        raw_file = out_dir / "reference_raw.txt"
        mp3_file = out_dir / "synthetic_lecture.mp3"
        wav_file = out_dir / "synthetic_lecture.wav"
        manifest_file = out_dir / "manifest.json"

        for f in (punct_file, raw_file, mp3_file, wav_file, manifest_file):
            self.assertTrue(f.is_file(), f"Missing output file: {f}")

        punct_text = punct_file.read_text(encoding="utf-8")
        raw_text = raw_file.read_text(encoding="utf-8")
        self.assertEqual(len(punct_text.splitlines()), 10)
        self.assertIn("。", punct_text)
        self.assertNotIn("。", raw_text)
        self.assertNotIn("，", raw_text)

        saved_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        self.assertEqual(saved_manifest["files"]["audio_wav"], "synthetic_lecture.wav")

    def test_cli_offline_mock_entrypoint(self) -> None:
        out_dir = self.tmp / "cli_out"
        argv = [
            "generate_domain_corpus.py",
            "--glossary",
            str(self.db_glossary),
            "--out-dir",
            str(out_dir),
            "--num-sentences",
            "6",
            "--offline-mock",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(gdc, "synthesize_speech_mp3", side_effect=_fake_tts_mp3),
            patch.object(gdc, "convert_mp3_to_wav_16k_mono", side_effect=_fake_mp3_to_wav),
        ):
            rc = gdc.main()
        self.assertEqual(rc, 0)
        self.assertTrue((out_dir / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
