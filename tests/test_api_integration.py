"""End-to-end integration tests for StudyMate FastAPI backend (/, /ui, /static, /health, /demo-sample, /transcribe, /enhance)."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.main as main_module


def _mock_getenv(k: str, d: str = "") -> str:
    return "fake_key_for_test" if k == "GEMINI_API_KEY" else os.environ.get(k, d)


class FastAPIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.mkdtemp(prefix="studymate_api_db_")
        cls._prev_db_env = os.environ.get("STUDYMATE_DB_PATH")
        os.environ["STUDYMATE_DB_PATH"] = str(Path(cls._tmp_dir) / "api_test.db")
        cls._client_cm = TestClient(main_module.app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)
        if cls._prev_db_env is None:
            os.environ.pop("STUDYMATE_DB_PATH", None)
        else:
            os.environ["STUDYMATE_DB_PATH"] = cls._prev_db_env
        shutil.rmtree(cls._tmp_dir, ignore_errors=True)

    def test_01_root_serves_ui_and_health_returns_json(self) -> None:
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("text/html", r_home.headers.get("content-type", ""))
        self.assertIn("Thằn Lằn Học Thuật AI", r_home.text)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        h = r_health.json()
        self.assertEqual(h["status"], "healthy")
        self.assertTrue(h["model_loaded"])
        self.assertEqual(h["device"], "cuda")
        self.assertEqual(h["compute_type"], "int8")
        self.assertGreaterEqual(h["beam_size"], 1)

    def test_02_ui_multilingual_relative_urls_and_static_mascots(self) -> None:
        r_ui = self.client.get("/ui")
        self.assertEqual(r_ui.status_code, 200)
        html = r_ui.text

        # Must NEVER hardcode localhost / 127.0.0.1 so Cloudflare Tunnel works remotely
        self.assertNotIn("127.0.0.1", html)
        self.assertNotIn("localhost", html)

        # Must use relative API paths and have 3 language buttons
        for expected in (
            "fetch('/transcribe'",
            "fetch('/enhance'",
            "fetch('/demo-sample'",
            'data-lang-btn="vi"',
            'data-lang-btn="en"',
            'data-lang-btn="zh-TW"',
            "studymate_ui_lang",
        ):
            self.assertIn(expected, html)

        # Verify all 3 mascot static assets serve cleanly
        for asset in ("/static/mascot_avatar.png", "/static/mascot_center.png", "/static/mascot_terms.png"):
            r_img = self.client.get(asset)
            self.assertEqual(r_img.status_code, 200, f"Missing static asset {asset}")
            self.assertIn("image/png", r_img.headers.get("content-type", ""))

        # Verify V8 JS syntax & 100% i18n key parity across vi / en / zh-TW in index.html
        node_bin = shutil.which("node")
        if node_bin:
            checker = r"""
const fs = require('fs');
const vm = require('vm');
const html = fs.readFileSync('app/static/index.html', 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
const js = scripts[scripts.length - 1][1];
new vm.Script(js);
const i18nMatch = js.match(/const UI_I18N = (\{[\s\S]*?\n\});/);
const dict = vm.runInNewContext('(' + i18nMatch[1] + ')');
const baseKeys = Object.keys(dict['vi']).sort();
for (const lang of ['vi', 'en', 'zh-TW']) {
  const keys = Object.keys(dict[lang]).sort();
  if (JSON.stringify(keys) !== JSON.stringify(baseKeys)) {
    throw new Error('Key mismatch in ' + lang);
  }
}
const usedStatic = [...html.matchAll(/data-i18n(?:-placeholder)?="([a-z0-9_.]+)"/g)].map(m => m[1]);
const usedJs = [...js.matchAll(/(?:\bt|setStatusI18n)\('([a-z0-9_.]+)'/g)].map(m => m[1]);
for (const k of [...usedStatic, ...usedJs]) {
  if (!dict['vi'][k] || !dict['en'][k] || !dict['zh-TW'][k]) {
    throw new Error('Missing UI translation key: ' + k);
  }
}
console.log('UI_JS_AND_I18N_OK');
"""
            proc = subprocess.run([node_bin, "-e", checker], cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True)
            self.assertIn("UI_JS_AND_I18N_OK", proc.stdout)

    def test_03_synced_demo_sample(self) -> None:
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

    def test_04_transcribe_short_wav_and_enhance_contract(self) -> None:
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
        with patch("app.llm_postprocess.os.getenv", side_effect=_mock_getenv), \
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
        self.assertIsInstance(enh_json.get("lecture_id"), int)

    def test_05_phase2_lectures_glossary_ask_and_summarize_endpoints(self) -> None:
        # 1. Seed a saved lecture + glossary via /enhance
        mock_enhance_output = {
            "segments": [{"id": 0, "text_clean": "匯入 Excel 前請檢查不要有合併儲存格。"}],
            "corrections": [],
            "terms": [
                {
                    "term_original": "合併儲存格",
                    "term_zh": "合併儲存格",
                    "explanation_vi": "Không để ô gộp ở viền bảng Excel.",
                    "segment_ids": [0],
                }
            ],
        }
        with patch("app.llm_postprocess.os.getenv", side_effect=_mock_getenv), \
             patch("app.llm_postprocess.genai.Client"), \
             patch("app.llm_postprocess.call_gemini_json", return_value=mock_enhance_output):
            r_enh = self.client.post(
                "/enhance",
                json={
                    "segments": [{"start": 48.0, "end": 52.0, "text": "匯入 Excel 前請檢查不要有合併儲存格"}],
                    "file_name": "powerbi_demo.wav",
                    "title": "Power BI Tuần 1",
                },
            )
        self.assertEqual(r_enh.status_code, 200)
        lec_id = r_enh.json()["lecture_id"]

        # 2. Verify GET /lectures and GET /lectures/{id}
        r_list = self.client.get("/lectures")
        self.assertEqual(r_list.status_code, 200)
        self.assertTrue(any(item["id"] == lec_id for item in r_list.json()["lectures"]))

        r_detail = self.client.get(f"/lectures/{lec_id}")
        self.assertEqual(r_detail.status_code, 200)
        self.assertEqual(r_detail.json()["title"], "Power BI Tuần 1")
        self.assertIsNotNone(r_detail.json()["enhanced"])

        self.assertEqual(self.client.get("/lectures/999999").status_code, 404)

        # 3. Verify GET /glossary and GET /glossary/export.csv
        r_glo = self.client.get("/glossary")
        self.assertEqual(r_glo.status_code, 200)
        self.assertTrue(any(t["term_zh"] == "合併儲存格" for t in r_glo.json()["terms"]))

        r_csv = self.client.get("/glossary/export.csv")
        self.assertEqual(r_csv.status_code, 200)
        self.assertIn("text/csv", r_csv.headers.get("content-type", ""))
        self.assertIn("合併儲存格", r_csv.content.decode("utf-8-sig"))

        # 4. Verify POST /ask with [MM:SS] citation
        mock_ask_output = {
            "answer": "Trước khi nạp Excel vào Power BI, cần kiểm tra không có ô gộp (合併儲存格) [00:48].",
            "citations": [{"timestamp": "00:48", "quote": "匯入 Excel 前請檢查不要有合併儲存格。"}],
        }
        with patch("app.llm_postprocess.os.getenv", side_effect=_mock_getenv), \
             patch("app.llm_postprocess.genai.Client"), \
             patch("app.llm_postprocess.call_gemini_json", return_value=mock_ask_output):
            r_ask = self.client.post(
                "/ask",
                json={"lecture_id": lec_id, "question": "Cần kiểm tra gì trước khi nạp Excel?", "ui_lang": "vi"},
            )
        self.assertEqual(r_ask.status_code, 200)
        ask_data = r_ask.json()
        self.assertIn("[00:48]", ask_data["answer"])
        self.assertEqual(ask_data["citations"][0]["seconds"], 48.0)

        self.assertEqual(self.client.post("/ask", json={"lecture_id": lec_id, "question": "   "}).status_code, 400)

        # 5. Verify POST /summarize (outline + flashcards)
        mock_sum_output = {
            "outline": [
                {"timestamp": "00:48", "title": "Kiểm tra định dạng bảng Excel", "points": ["Loại bỏ ô gộp (合併儲存格)"]}
            ],
            "flashcards": [
                {
                    "term_zh": "合併儲存格",
                    "term_en": "Merged Cells",
                    "timestamp": "00:48",
                    "question": "Vì sao cần bỏ 合併儲存格 trước khi đưa vào Power BI?",
                    "answer": "Để bảng dữ liệu giữ cấu trúc bản ghi chuẩn khi nạp vào Power BI.",
                }
            ],
        }
        with patch("app.llm_postprocess.os.getenv", side_effect=_mock_getenv), \
             patch("app.llm_postprocess.genai.Client"), \
             patch("app.llm_postprocess.call_gemini_json", return_value=mock_sum_output):
            r_sum = self.client.post("/summarize", json={"lecture_id": lec_id, "ui_lang": "vi"})
        self.assertEqual(r_sum.status_code, 200)
        sum_data = r_sum.json()
        self.assertEqual(sum_data["outline"][0]["seconds"], 48.0)
        self.assertEqual(sum_data["flashcards"][0]["term_zh"], "合併儲存格")


if __name__ == "__main__":
    unittest.main()
