import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import database, llm_postprocess, main


class TestGemini503BackoffAndBatchSplit(unittest.TestCase):
    def setUp(self):
        llm_postprocess._MODEL_COOLDOWN_UNTIL.clear()

    def test_all_four_models_503_round1_then_recover_round2_and_skip_429(self):
        calls = []
        sleeps = []

        def fake_generate_content(model, contents, config):
            calls.append(model)
            # Round 1: gemini-2.5-flash hits 429 (must NOT be retried in round 2);
            # other 3 models hit 503 UNAVAILABLE in round 1.
            if len(calls) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            if len(calls) <= 4:
                raise RuntimeError("503 UNAVAILABLE: high demand")
            # Round 2 first retry succeeds
            return SimpleNamespace(text='{"status": "recovered_round_2"}')

        fake_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=fake_generate_content)
        )

        with patch.object(llm_postprocess.time, "sleep", side_effect=lambda s: sleeps.append(s)):
            result = llm_postprocess.call_gemini_json(
                fake_client,
                "gemini-2.5-flash",
                "test prompt",
            )

        self.assertEqual(result, {"status": "recovered_round_2"})
        # Round 1 tried all 4 models; Round 2 retried gemini-3.5-flash-lite (skipping 429 gemini-2.5-flash)
        self.assertEqual(
            calls,
            [
                "gemini-2.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.6-flash",
                "gemini-3.7-flash",
                "gemini-3.5-flash-lite",
            ],
        )
        self.assertEqual(len(sleeps), 1)
        self.assertTrue(3.0 <= sleeps[0] <= 4.0)

    def test_all_models_503_across_all_rounds_raises_unavailable_error(self):
        sleeps = []

        def always_503(model, contents, config):
            raise RuntimeError("503 UNAVAILABLE: overloaded")

        fake_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=always_503)
        )

        with patch.object(llm_postprocess.time, "sleep", side_effect=lambda s: sleeps.append(s)):
            with self.assertRaises(llm_postprocess.GeminiServiceUnavailableError):
                llm_postprocess.call_gemini_json(fake_client, "gemini-2.5-flash", "test")

        # 2 backoff waits: round 2 (~3-4s) and round 3 (~6-8s)
        self.assertEqual(len(sleeps), 2)
        self.assertTrue(3.0 <= sleeps[0] <= 4.0)
        self.assertTrue(6.0 <= sleeps[1] <= 8.0)

    def test_enhance_transcript_splits_batch_on_503_when_over_30_segments(self):
        segments = [
            {"start": float(i), "end": float(i + 1), "text": f"段落內容 {i}"}
            for i in range(40)
        ]
        seen_batch_sizes = []

        def fake_call(client, model_name, prompt, **kwargs):
            # Count [id] lines in prompt
            ids = [
                int(line.split("]")[0][1:])
                for line in prompt.splitlines()
                if line.startswith("[") and "] (" in line
            ]
            seen_batch_sizes.append(len(ids))
            if len(ids) > 30:
                raise llm_postprocess.GeminiServiceUnavailableError("503 UNAVAILABLE")
            return {
                "segments": [{"id": sid, "text_clean": f"已校對 {sid}。"} for sid in ids],
                "corrections": [],
                "terms": [],
            }

        with patch.object(llm_postprocess, "_get_gemini_client", return_value=(object(), "gemini-2.5-flash")), \
             patch.object(llm_postprocess, "call_gemini_json", side_effect=fake_call), \
             patch.object(llm_postprocess.time, "sleep"):
            res = llm_postprocess.enhance_transcript(segments=segments, batch_size=60)

        self.assertEqual(seen_batch_sizes, [40, 20, 20])
        self.assertEqual(len(res["segments"]), 40)
        self.assertEqual(res["segments"][0]["text_clean"], "已校對 0。")
        self.assertEqual(res["segments"][39]["text_clean"], "已校對 39。")


class TestEnhanceHttp503AndLayer2Cache(unittest.TestCase):
    def test_enhance_ask_summarize_return_http_503_when_all_models_down(self):
        client = TestClient(main.app)
        sample_segs = [{"start": 0.0, "end": 3.0, "text": "Power BI 教學"}]

        err = llm_postprocess.GeminiServiceUnavailableError("503 UNAVAILABLE")
        with patch.object(main, "enhance_transcript", side_effect=err):
            r_enh = client.post("/enhance", json={"segments": sample_segs})
        self.assertEqual(r_enh.status_code, 503)
        self.assertIn("503", r_enh.json()["detail"])

        with patch.object(main, "answer_lecture_question", side_effect=err):
            r_ask = client.post("/ask", json={"question": "Power BI 是什麼？", "segments": sample_segs})
        self.assertEqual(r_ask.status_code, 503)
        self.assertIn("503", r_ask.json()["detail"])

        with patch.object(main, "generate_study_summary", side_effect=err):
            r_sum = client.post("/summarize", json={"segments": sample_segs})
        self.assertEqual(r_sum.status_code, 503)
        self.assertIn("503", r_sum.json()["detail"])

    def test_enhance_returns_sqlite_layer2_cache_hit_and_respects_force_reprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "layer2_cache.db"
            sample_segs = [{"start": 0.0, "end": 4.0, "text": "我們今天學習 Power BI 直條圖"}]
            fake_enhanced = {
                "llm_model": "gemini-2.5-flash",
                "course_name": "商業智慧與 Power BI（資料視覺化）",
                "processing_seconds": 1.2,
                "layer1_raw_text": "我們今天學習 Power BI 直條圖",
                "layer2_clean_text": "我們今天學習 Power BI 直條圖。",
                "segments": [
                    {
                        "id": 0,
                        "start": 0.0,
                        "end": 4.0,
                        "text_raw": "我們今天學習 Power BI 直條圖",
                        "text_clean": "我們今天學習 Power BI 直條圖。",
                    }
                ],
                "corrections": [],
                "terms": [],
            }

            mock_enhance = MagicMock(side_effect=lambda **kwargs: dict(fake_enhanced))

            with patch.dict(os.environ, {"STUDYMATE_DB_PATH": str(db_file)}, clear=False), \
                 patch.object(main, "enhance_transcript", mock_enhance):
                lecture_id = database.save_lecture(
                    {"file_name": "demo.wav", "segments": sample_segs, "timing": {"audio_duration_seconds": 4.0}},
                    db_path=db_file,
                )
                client = TestClient(main.app)

                # 1) First /enhance -> miss, calls Gemini once and saves Layer 2 to SQLite
                r1 = client.post(
                    "/enhance",
                    json={
                        "lecture_id": lecture_id,
                        "segments": sample_segs,
                        "glossary_id": "powerbi",
                    },
                )
                self.assertEqual(r1.status_code, 200)
                b1 = r1.json()
                self.assertFalse(b1["cache_hit"])
                self.assertEqual(b1["lecture_id"], lecture_id)
                self.assertEqual(mock_enhance.call_count, 1)

                # 2) Repeat /enhance with same lecture_id + glossary_id -> cache_hit=True, zero Gemini calls
                r2 = client.post(
                    "/enhance",
                    json={
                        "lecture_id": lecture_id,
                        "segments": sample_segs,
                        "glossary_id": "powerbi",
                    },
                )
                self.assertEqual(r2.status_code, 200)
                b2 = r2.json()
                self.assertTrue(b2["cache_hit"])
                self.assertEqual(b2["lecture_id"], lecture_id)
                self.assertEqual(b2["segments"], b1["segments"])
                self.assertEqual(mock_enhance.call_count, 1)

                # 3) force_reprocess=True -> bypasses cache and calls Gemini again
                r3 = client.post(
                    "/enhance",
                    json={
                        "lecture_id": lecture_id,
                        "segments": sample_segs,
                        "glossary_id": "powerbi",
                        "force_reprocess": True,
                    },
                )
                self.assertEqual(r3.status_code, 200)
                self.assertFalse(r3.json()["cache_hit"])
                self.assertEqual(mock_enhance.call_count, 2)


if __name__ == "__main__":
    unittest.main()
