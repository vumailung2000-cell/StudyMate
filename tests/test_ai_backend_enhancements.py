import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.llm_postprocess as lp
import app.main as main_app


class AIBackendEnhancementsTests(unittest.TestCase):
    def setUp(self) -> None:
        lp._MODEL_COOLDOWN_UNTIL.clear()

    def tearDown(self) -> None:
        lp._MODEL_COOLDOWN_UNTIL.clear()

    def test_fast_429_failover_to_gemini_2_5_flash_and_cooldown(self) -> None:
        calls: list[str] = []

        class FakeModels:
            def generate_content(self, model: str, contents: str, config: object):
                calls.append(model)
                if model == "gemini-3.7-flash":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
                if model == "gemini-2.5-flash":
                    return SimpleNamespace(text='{"answer": "ok"}')
                raise AssertionError(f"Unexpected fallback model: {model}")

        fake_client = SimpleNamespace(models=FakeModels())

        t0 = time.perf_counter()
        res1 = lp.call_gemini_json(fake_client, "gemini-3.7-flash", "hello", retries=2)
        elapsed = time.perf_counter() - t0

        self.assertEqual(res1, {"answer": "ok"})
        self.assertEqual(calls, ["gemini-3.7-flash", "gemini-2.5-flash"])
        self.assertLess(elapsed, 1.0)
        self.assertGreater(lp._MODEL_COOLDOWN_UNTIL["gemini-3.7-flash"] - time.monotonic(), 250.0)

        # Second call skips cooled-down primary model immediately
        calls.clear()
        res2 = lp.call_gemini_json(fake_client, "gemini-3.7-flash", "hello again", retries=2)
        self.assertEqual(res2, {"answer": "ok"})
        self.assertEqual(calls, ["gemini-2.5-flash"])

    def test_safe_json_parser_recovers_truncated_and_unescaped_output(self) -> None:
        # 1. Unescaped newline inside answer
        with_newline = '```json\n{"answer": "Line 1\nLine 2 [00:10]", "citations": []}\n```'
        parsed1 = lp._parse_gemini_json(with_newline)
        self.assertIn("Line 1", parsed1["answer"])
        self.assertIn("Line 2", parsed1["answer"])

        # 2. Truncated JSON containing code snippet & quotes
        truncated = (
            '{"answer": "Dùng lệnh \\"SELECT * FROM students\\"\\n```sql\\nSELECT 1;\\n``` [00:15]", '
            '"citations": [{"timestamp": "00:15", "quote": "SELECT"}], '
            '"suggested_questions": ["Khóa ngoại là gì?", "Chuẩn hóa 3NF là gì?"'
        )
        parsed2 = lp._parse_gemini_json(truncated)
        self.assertIn("SELECT * FROM students", parsed2["answer"])
        self.assertTrue(parsed2.get("_recovered_from_malformed_json"))
        self.assertEqual(parsed2["citations"][0]["timestamp"], "00:15")

    def test_get_glossaries_endpoint(self) -> None:
        client = TestClient(main_app.app)
        resp = client.get("/glossaries")
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertIn("glossaries", payload)
        by_id = {g["id"]: g for g in payload["glossaries"]}
        self.assertIn("powerbi", by_id)
        self.assertIn("database", by_id)
        self.assertIn("auto", by_id)
        self.assertTrue(by_id["database"]["course_name"])

    def test_post_enhance_with_database_glossary_id_and_auto_mode(self) -> None:
        captured_prompts: list[str] = []

        def fake_call_gemini(_client, _model, prompt, retries=2):
            captured_prompts.append(prompt)
            return {
                "segments": [{"id": 0, "text_clean": "今天介紹關聯式資料庫與主鍵。"}],
                "corrections": [],
                "terms": [],
            }

        client = TestClient(main_app.app)
        with (
            patch.object(lp, "_get_gemini_client", return_value=(object(), "gemini-2.5-flash")),
            patch.object(lp, "call_gemini_json", side_effect=fake_call_gemini),
            patch.object(main_app, "upsert_glossary_terms", return_value=None),
            patch.object(main_app, "save_lecture", return_value=99),
        ):
            resp = client.post(
                "/enhance",
                json={
                    "segments": [{"start": 0.0, "end": 4.0, "text": "今天介紹關聯式資料庫與主鍵"}],
                    "glossary_id": "database",
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["lecture_id"], 99)
            self.assertIn("關聯式資料庫", captured_prompts[-1])
            self.assertIn("主鍵", captured_prompts[-1])

            # auto mode uses no built-in glossary file, only slide/custom keywords
            resp_auto = client.post(
                "/enhance",
                json={
                    "segments": [{"start": 0.0, "end": 4.0, "text": "測試自動模式"}],
                    "glossary_id": "auto",
                    "slide_keywords": ["B-Tree"],
                },
            )
            self.assertEqual(resp_auto.status_code, 200)
            self.assertIn("B-Tree", captured_prompts[-1])
            self.assertNotIn("標準術語：合併儲存格", captured_prompts[-1])

            # Invalid glossary_id rejected with 400
            resp_bad = client.post(
                "/enhance",
                json={
                    "segments": [{"start": 0.0, "end": 4.0, "text": "test"}],
                    "glossary_id": "../secret",
                },
            )
            self.assertEqual(resp_bad.status_code, 400)

    def test_post_ask_with_history_slides_terms_and_suggested_questions(self) -> None:
        captured_prompts: list[str] = []

        def fake_call_gemini(_client, _model, prompt, retries=2):
            captured_prompts.append(prompt)
            return {
                "answer": "Khóa chính (主鍵 / Primary Key) dùng để định danh duy nhất mỗi bản ghi [00:12] [Slide 2].",
                "citations": [{"timestamp": "00:12", "quote": "主鍵用來唯一識別每筆資料"}],
                "suggested_questions": [
                    "Khóa ngoại (外來鍵) liên kết với khóa chính như thế nào?",
                    "Khi nào cần dùng chuẩn hóa 3NF?",
                ],
            }

        # 8 turns in history to verify trimming to at most 6 recent turns
        history = [
            {"question": f"Câu hỏi cũ {i}", "answer": f"Trả lời cũ {i}"}
            for i in range(1, 9)
        ]

        client = TestClient(main_app.app)
        with (
            patch.object(lp, "_get_gemini_client", return_value=(object(), "gemini-2.5-flash")),
            patch.object(lp, "call_gemini_json", side_effect=fake_call_gemini),
        ):
            resp = client.post(
                "/ask",
                json={
                    "question": "Giải thích kỹ hơn về khóa chính đó?",
                    "ui_lang": "vi",
                    "course_name": "資料庫系統",
                    "segments": [
                        {"start": 0.0, "end": 10.0, "text_clean": "今天講關聯式資料庫。"},
                        {"start": 12.0, "end": 22.0, "text_clean": "主鍵用來唯一識別每筆資料，不可重複。"},
                    ],
                    "slide_pages": [
                        {"page": 1, "text": "資料庫系統簡介"},
                        {"page": 2, "text": "主鍵 Primary Key\n唯一識別每一筆資料，不可為 NULL"},
                    ],
                    "terms": [
                        {"term_zh": "主鍵", "term_en": "Primary Key", "meaning_vi": "Khóa chính"}
                    ],
                    "history": history,
                },
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["slide_context_used"])
        self.assertEqual(len(body["suggested_questions"]), 2)
        self.assertEqual(body["citations"][0]["timestamp"], "00:12")

        prompt = captured_prompts[0]
        self.assertIn("Câu hỏi cũ 8", prompt)
        self.assertNotIn("Câu hỏi cũ 1", prompt)
        self.assertIn("[Slide 2]", prompt)
        self.assertIn("Primary Key", prompt)
        self.assertIn("Bài giảng và slide hiện tại chưa đề cập đến nội dung này.", prompt)


if __name__ == "__main__":
    unittest.main()
