"""Unit tests for 0%-GPU Paste Text mode (segments with start=None, end=None)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app.database as db
import app.llm_postprocess as llm_mod
import app.main as main_mod


class TestTextModeEnhance(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="studymate_textmode_")
        self._db_path = Path(self._tmpdir.name) / "test.db"
        self._orig_db_path = db.DEFAULT_DB_PATH
        db.DEFAULT_DB_PATH = self._db_path
        db.init_db()

    def tearDown(self) -> None:
        db.DEFAULT_DB_PATH = self._orig_db_path
        self._tmpdir.cleanup()

    def test_post_enhance_null_timestamps_preserves_none_and_saves_history(self) -> None:
        fake_gemini_response = {
            "segments": [
                {"id": 0, "text_clean": "今天我們介紹 Power BI 的直條圖設計。"},
                {"id": 1, "text_clean": "匯入 Excel 前要先檢查合併儲存格。"},
            ],
            "corrections": [
                {
                    "segment_id": 0,
                    "original": "紙條圖",
                    "corrected": "直條圖",
                    "reason": "同音誤辨",
                }
            ],
            "terms": [
                {
                    "term_original": "合併儲存格",
                    "term_zh": "合併儲存格",
                    "pinyin": "hé bìng chǔ cún gé",
                    "term_en": "Merged Cells",
                    "meaning_vi": "Ô được gộp",
                    "explanation_vi": "Các ô liền kề bị gộp thành một ô trong Excel.",
                    "segment_ids": [1],
                }
            ],
        }

        payload = {
            "segments": [
                {"start": None, "end": None, "text": "今天我們介紹 Power BI 的紙條圖設計"},
                {"start": None, "end": None, "text": "匯入 Excel 前要先檢查合併儲存格"},
            ],
            "glossary_id": "powerbi",
            "file_name": "pasted_notes_20261216_230000.txt",
            "title": "Power BI Ghi chú nhanh",
        }

        with (
            patch.object(llm_mod, "_get_gemini_client", return_value=(MagicMock(), "gemini-2.5-flash")),
            patch.object(llm_mod, "call_gemini_json", return_value=fake_gemini_response),
        ):
            client = TestClient(main_mod.app)
            resp = client.post("/enhance", json=payload)

        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()

        # Timestamps must remain None (never fabricated)
        self.assertEqual(len(body["segments"]), 2)
        for seg in body["segments"]:
            self.assertIsNone(seg["start"])
            self.assertIsNone(seg["end"])

        # Correction keeps timestamp_sec=None
        self.assertEqual(len(body["corrections"]), 1)
        self.assertIsNone(body["corrections"][0]["timestamp_sec"])

        # Term keeps empty timestamps list and accurate occurrence_count
        self.assertEqual(len(body["terms"]), 1)
        self.assertEqual(body["terms"][0]["timestamps"], [])
        self.assertEqual(body["terms"][0]["timestamps_formatted"], [])
        self.assertGreaterEqual(body["terms"][0]["occurrence_count"], 1)

        # Persisted cleanly into SQLite history
        lec_id = body.get("lecture_id")
        self.assertIsInstance(lec_id, int)

        rec = db.get_lecture(lec_id)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["file_name"], "pasted_notes_20261216_230000.txt")
        self.assertEqual(rec["duration_seconds"], 0.0)
        self.assertEqual(len(rec["enhanced"]["segments"]), 2)
        self.assertIsNone(rec["enhanced"]["segments"][0]["start"])


if __name__ == "__main__":
    unittest.main()
