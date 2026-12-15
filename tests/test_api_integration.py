"""End-to-end integration tests for StudyMate FastAPI backend (/, /health, /ui, /demo-sample, /transcribe, /enhance)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.main as main_module


class FastAPIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._client_cm = TestClient(main_module.app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)

    def test_01_root_and_health_endpoints(self) -> None:
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertEqual(r_home.json()["status"], "running")

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        h = r_health.json()
        self.assertEqual(h["status"], "healthy")
        self.assertTrue(h["model_loaded"])
        self.assertEqual(h["device"], "cuda")
        self.assertEqual(h["compute_type"], "int8")
        self.assertGreaterEqual(h["beam_size"], 1)

    def test_02_ui_and_synced_demo_sample(self) -> None:
        r_ui = self.client.get("/ui")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("StudyMate", r_ui.text)
        self.assertIn("downloadSRT()", r_ui.text)

        r_demo = self.client.get("/demo-sample")
        self.assertEqual(r_demo.status_code, 200)
        demo = r_demo.json()
        self.assertEqual(len(demo["segments"]), 25)
        self.assertTrue(demo.get("subtitles_srt"))
        enh = demo["enhanced_demo"]
        max_end = demo["segments"][-1]["end"]
        for c in enh["corrections"]:
            self.assertLessEqual(c["timestamp_sec"], max_end)
        canonical_names = {t["term_zh"] for t in enh["terms"]}
        self.assertIn("合併儲存格", canonical_names)

    def test_03_transcribe_short_wav_and_enhance_contract(self) -> None:
        sample_wav = PROJECT_ROOT / "audio" / "mic_test_soundpeats.wav"
        if not sample_wav.is_file():
            self.skipTest("Sample WAV audio/mic_test_soundpeats.wav not present")

        with sample_wav.open("rb") as fh:
            r_asr = self.client.post(
                "/transcribe",
                files={"file": ("mic_test_soundpeats.wav", fh, "audio/wav")},
            )
        self.assertEqual(r_asr.status_code, 200)
        asr_json = r_asr.json()
        self.assertEqual(asr_json["status"], "success")
        self.assertGreater(asr_json["timing"]["audio_duration_seconds"], 0)
        self.assertIsInstance(asr_json["segments"], list)
        self.assertIn("-->", asr_json["subtitles_srt"])

        # Test /enhance 3-layer contract deterministically without external network dependency
        mock_llm_output = {
            "segments": [{"id": 0, "text_clean": "檢查表格四周不要有合併儲存格。"}],
            "corrections": [
                {"segment_id": 0, "original": "合併欄位", "corrected": "合併儲存格", "reason": "別名標準化"}
            ],
            "terms": [
                {
                    "term_original": "合併欄位",
                    "term_zh": "合併儲存格",
                    "explanation_vi": "Gộp nhiều ô liền kề trong Excel.",
                    "segment_ids": [0],
                }
            ],
        }
        with patch("app.llm_postprocess.os.getenv", side_effect=lambda k, d="": "fake_key_for_test" if k == "GEMINI_API_KEY" else d), \
             patch("app.llm_postprocess.genai.Client"), \
             patch("app.llm_postprocess.call_gemini_json", return_value=mock_llm_output):
            r_enh = self.client.post(
                "/enhance",
                json={
                    "segments": [{"start": 48.02, "end": 52.18, "text": "檢查表格四周不要有合併欄位"}],
                    "extra_keywords": ["DAX"],
                },
            )
        self.assertEqual(r_enh.status_code, 200)
        enh_json = r_enh.json()
        self.assertEqual(enh_json["segments"][0]["text_raw"], "檢查表格四周不要有合併欄位")
        self.assertEqual(enh_json["segments"][0]["text_clean"], "檢查表格四周不要有合併儲存格。")
        self.assertEqual(len(enh_json["corrections"]), 1)
        self.assertEqual(enh_json["terms"][0]["term_zh"], "合併儲存格")
        self.assertIn("合併欄位", enh_json["terms"][0]["term_originals"])


if __name__ == "__main__":
    unittest.main()
