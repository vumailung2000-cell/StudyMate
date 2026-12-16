import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import database, llm_postprocess, main


class TestSqliteWalAndMigration(unittest.TestCase):
    def test_sqlite_wal_mode_and_cache_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "wal_test.db"
            database.init_db(db_file)
            with database._connect(db_file) as conn:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                sync = conn.execute("PRAGMA synchronous;").fetchone()[0]
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(lectures)").fetchall()
                }
                indexes = {
                    row["name"]
                    for row in conn.execute("PRAGMA index_list(lectures)").fetchall()
                }
            self.assertEqual(str(mode).lower(), "wal")
            self.assertEqual(int(sync), 1)  # NORMAL == 1
            self.assertIn("audio_sha256", cols)
            self.assertIn("pipeline_signature", cols)
            self.assertIn("idx_lectures_audio_cache", indexes)

    def test_legacy_db_migrates_safely_with_cache_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(str(db_file))
            try:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE lectures (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            title TEXT NOT NULL,
                            file_name TEXT NOT NULL,
                            duration_seconds REAL NOT NULL DEFAULT 0,
                            language TEXT NOT NULL DEFAULT 'zh',
                            asr_json TEXT NOT NULL,
                            enhanced_json TEXT,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
            finally:
                conn.close()
            database.init_db(db_file)
            with database._connect(db_file) as conn:
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(lectures)").fetchall()
                }
            self.assertIn("audio_sha256", cols)
            self.assertIn("pipeline_signature", cols)


class TestTranscribeSha256Cache(unittest.TestCase):
    def test_transcribe_cache_miss_hit_and_force_reprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "cache_test.db"
            fake_segment = SimpleNamespace(start=1.2, end=3.4, text="歡迎來到 Power BI 課程")
            fake_info = SimpleNamespace(language="zh", language_probability=0.98, duration=4.0)

            fake_model = MagicMock()
            fake_model.transcribe.side_effect = lambda *args, **kwargs: (iter([fake_segment]), fake_info)

            fake_ffmpeg_run = MagicMock()

            env_patch = {
                "STUDYMATE_DB_PATH": str(db_file),
                "STUDYMATE_ASR_BEAM_SIZE": "1",
                "STUDYMATE_VAD_MIN_SILENCE_MS": "600",
            }
            with patch.dict(os.environ, env_patch, clear=False), \
                 patch.object(main, "asr_model", fake_model), \
                 patch.object(main.shutil, "which", return_value="ffmpeg"), \
                 patch.object(main.subprocess, "run", fake_ffmpeg_run):
                client = TestClient(main.app)

                audio_bytes = b"RIFF0000WAVEfmt-studymate-test-audio-bytes"

                # 1) First request -> cache miss, runs FFmpeg + ASR with tuned VAD/beam
                r1 = client.post(
                    "/transcribe",
                    files={"file": ("lecture1.wav", audio_bytes, "audio/wav")},
                )
                self.assertEqual(r1.status_code, 200)
                body1 = r1.json()
                self.assertEqual(body1["status"], "success")
                self.assertFalse(body1["cache_hit"])
                self.assertIsInstance(body1["lecture_id"], int)
                self.assertEqual(len(body1["segments"]), 1)
                self.assertEqual(fake_model.transcribe.call_count, 1)
                self.assertEqual(fake_ffmpeg_run.call_count, 1)

                _, kwargs = fake_model.transcribe.call_args
                self.assertEqual(kwargs["beam_size"], 1)
                self.assertEqual(
                    kwargs["vad_parameters"],
                    {
                        "min_silence_duration_ms": 600,
                        "speech_pad_ms": 400,
                        "max_speech_duration_s": 20,
                    },
                )

                # 2) Identical file -> cache hit, skips FFmpeg & GPU completely
                r2 = client.post(
                    "/transcribe",
                    files={"file": ("lecture1_copy.wav", audio_bytes, "audio/wav")},
                )
                self.assertEqual(r2.status_code, 200)
                body2 = r2.json()
                self.assertTrue(body2["cache_hit"])
                self.assertEqual(body2["lecture_id"], body1["lecture_id"])
                self.assertEqual(body2["segments"], body1["segments"])
                self.assertEqual(body2["transcript"], body1["transcript"])
                self.assertEqual(fake_model.transcribe.call_count, 1)
                self.assertEqual(fake_ffmpeg_run.call_count, 1)

                # 3) force_reprocess=true -> bypasses cache and runs ASR again
                r3 = client.post(
                    "/transcribe",
                    files={"file": ("lecture1.wav", audio_bytes, "audio/wav")},
                    data={"force_reprocess": "true"},
                )
                self.assertEqual(r3.status_code, 200)
                body3 = r3.json()
                self.assertFalse(body3["cache_hit"])
                self.assertEqual(fake_model.transcribe.call_count, 2)
                self.assertEqual(fake_ffmpeg_run.call_count, 2)


class TestThinkingLevelAndFallback(unittest.TestCase):
    def setUp(self):
        llm_postprocess._MODEL_COOLDOWN_UNTIL.clear()

    def test_thinking_level_enabled_only_for_non_lite_gemini3(self):
        self.assertFalse(llm_postprocess._should_use_low_thinking("gemini-2.5-flash"))
        self.assertFalse(llm_postprocess._should_use_low_thinking("gemini-3.5-flash-lite"))
        self.assertTrue(llm_postprocess._should_use_low_thinking("gemini-3.6-flash"))
        self.assertTrue(llm_postprocess._should_use_low_thinking("gemini-3.7-flash"))

    def test_gemini_25_does_not_send_thinking_config(self):
        captured_configs = []

        def fake_generate_content(model, contents, config):
            captured_configs.append((model, config))
            return SimpleNamespace(text='{"ok": true}')

        fake_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=fake_generate_content)
        )
        res = llm_postprocess.call_gemini_json(
            fake_client,
            "gemini-2.5-flash",
            "hello",
            timeout_ms=45_000,
        )
        self.assertEqual(res, {"ok": True})
        self.assertEqual(len(captured_configs), 1)
        model_used, cfg = captured_configs[0]
        self.assertEqual(model_used, "gemini-2.5-flash")
        self.assertIsNone(cfg.thinking_config)
        self.assertEqual(cfg.http_options.timeout, 45_000)

    def test_thinking_400_error_retries_without_thinking_config(self):
        calls = []

        def fake_generate_content(model, contents, config):
            calls.append((model, config.thinking_config))
            if config.thinking_config is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported for this model")
            return SimpleNamespace(text='{"recovered": true}')

        fake_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=fake_generate_content)
        )
        res = llm_postprocess.call_gemini_json(fake_client, "gemini-3.6-flash", "hello")
        self.assertEqual(res, {"recovered": True})
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "gemini-3.6-flash")
        self.assertIsNotNone(calls[0][1])
        self.assertEqual(calls[1][0], "gemini-3.6-flash")
        self.assertIsNone(calls[1][1])


class TestRrfRagGlossaryAndSummary(unittest.TestCase):
    def test_rrf_rag_retrieves_relevant_segments_and_preserves_mmss(self):
        segments = []
        for i in range(90):
            start_sec = float(i * 10)
            text = f"這是第 {i} 段一般介紹，說明課堂流程與範例操作。"
            if i == 73:
                text = "在關聯式資料庫中，B+ Tree 索引可以大幅加速範圍查詢與主鍵檢索。"
            elif i == 74:
                text = "建立複合索引時必須注意最左前綴原則（Leftmost Prefix Rule）。"
            segments.append(
                {
                    "id": i,
                    "start": start_sec,
                    "end": start_sec + 9.0,
                    "text_clean": text,
                }
            )

        selected = llm_postprocess._select_relevant_segments(
            segments,
            "B+ Tree 索引與最左前綴原則",
            max_segments=20,
        )
        self.assertLessEqual(len(selected), 20)
        selected_ids = [s["id"] for s in selected]
        self.assertEqual(selected_ids, sorted(selected_ids))
        self.assertIn(73, selected_ids)
        self.assertIn(74, selected_ids)

        # Verify answer_lecture_question passes exact original [MM:SS] timestamps to prompt
        captured_prompts = []

        def fake_call(client, model_name, prompt, **kwargs):
            captured_prompts.append(prompt)
            return {
                "answer": "B+ Tree 索引可加速查詢 [12:10]。",
                "citations": [{"timestamp": "12:10", "quote": "B+ Tree 索引可以大幅加速範圍查詢"}],
                "suggested_questions": ["複合索引是什麼？"],
            }

        with patch.object(llm_postprocess, "_get_gemini_client", return_value=(object(), "gemini-2.5-flash")), \
             patch.object(llm_postprocess, "call_gemini_json", side_effect=fake_call):
            out = llm_postprocess.answer_lecture_question(
                segments=segments,
                question="B+ Tree 索引有什麼作用？",
                ui_lang="zh-TW",
            )
        self.assertEqual(len(captured_prompts), 1)
        # Segment 73 starts at 730s = 12:10; Segment 74 starts at 740s = 12:20
        self.assertIn("[12:10] 在關聯式資料庫中，B+ Tree 索引", captured_prompts[0])
        self.assertIn("[12:20] 建立複合索引時", captured_prompts[0])
        self.assertEqual(out["citations"][0]["timestamp"], "12:10")

    def test_dynamic_glossary_filtering_above_40_terms(self):
        glossary_terms = [
            {"zh": f"無關術語{i}", "pinyin": f"wu guan {i}", "en": f"DummyTerm{i}", "vi": "Khác"}
            for i in range(55)
        ]
        glossary_terms.append(
            {"zh": "直條圖", "pinyin": "zhí tiáo tú", "en": "Column Chart", "vi": "Biểu đồ cột"}
        )
        batch = [{"id": 0, "start": 0.0, "end": 5.0, "text": "我們今天畫一張直條圖 Column Chart"}]
        filtered = llm_postprocess._select_relevant_glossary_terms(batch, glossary_terms, max_terms=40)
        self.assertEqual(len(filtered), 40)
        self.assertEqual(filtered[0]["zh"], "直條圖")

    def test_summary_uses_temperature_03_and_keeps_schema(self):
        captured = {}

        def fake_call(client, model_name, prompt, **kwargs):
            captured["kwargs"] = kwargs
            captured["prompt"] = prompt
            return {
                "outline": [{"timestamp": "00:00", "title": "Intro", "points": ["Point 1"]}],
                "flashcards": [
                    {
                        "term_zh": "直條圖",
                        "term_en": "Column Chart",
                        "timestamp": "00:10",
                        "question": "直條圖適合比較什麼資料？",
                        "answer": "適合比較不同類別的數值大小。",
                    }
                ],
            }

        with patch.object(llm_postprocess, "_get_gemini_client", return_value=(object(), "gemini-2.5-flash")), \
             patch.object(llm_postprocess, "call_gemini_json", side_effect=fake_call):
            res = llm_postprocess.generate_study_summary(
                segments=[{"start": 0.0, "end": 10.0, "text_clean": "今天介紹直條圖。"}],
                ui_lang="vi",
            )
        self.assertEqual(captured["kwargs"].get("temperature"), 0.3)
        self.assertIn("Bloom", captured["prompt"])
        self.assertIn("outline", res)
        self.assertIn("flashcards", res)
        self.assertEqual(res["flashcards"][0]["term_zh"], "直條圖")


if __name__ == "__main__":
    unittest.main()
