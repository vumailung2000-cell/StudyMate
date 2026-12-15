"""Unit tests for StudyMate 3-layer LLM post-processing helpers (offline, no API calls)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm_postprocess import (
    add_extracted_term,
    build_glossary_index,
    build_prompt,
    load_glossary,
    validate_correction,
)


class LLMPostprocessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.glossary = load_glossary()
        self.terms = self.glossary["terms"]
        self.index = build_glossary_index(self.terms)
        self.segments = [
            {"id": 0, "start": 7.38, "end": 12.14, "text": "它可以將龐大的資料資料轉換成每關應用的互動式圖表"},
            {"id": 1, "start": 48.02, "end": 52.18, "text": "檢查的重點在於表格的四周不要有任何的合併欄位"},
            {"id": 2, "start": 120.0, "end": 125.0, "text": "這裡我們建立一個直條圖與欄位篩選器"},
        ]
        self.clean_map = {
            0: "它可以將龐大的資料，轉換成美觀易用的互動式圖表。",
            1: "檢查的重點，在於表格的四周不要有任何的合併儲存格。",
            2: "這裡我們建立一個直條圖與欄位篩選器。",
        }

    def test_prompt_contains_consistent_alias_example(self) -> None:
        prompt = build_prompt(self.segments[:2], "商業智慧與 Power BI", self.terms)
        self.assertIn('"term_original": "合併欄位", "term_zh": "合併儲存格"', prompt)
        self.assertNotIn('"term_original": "合併欄位", "term_zh": "直條圖"', prompt)

    def test_glossary_index_maps_canonical_and_alias(self) -> None:
        self.assertIn("合併儲存格", self.index)
        self.assertIn("合併欄位", self.index)
        self.assertEqual(self.index["合併欄位"]["zh"], "合併儲存格")

    def test_validate_correction_accepts_real_and_rejects_hallucinated(self) -> None:
        valid = validate_correction(
            {"segment_id": 0, "original": "每關應用", "corrected": "美觀易用", "reason": "同音誤辨"},
            self.segments,
            self.clean_map,
        )
        self.assertIsNotNone(valid)
        assert valid is not None
        self.assertEqual(valid["timestamp_sec"], 7.38)

        # Hallucinated original not in raw segment -> rejected
        hallucinated = validate_correction(
            {"segment_id": 0, "original": "不存在的詞", "corrected": "美觀易用", "reason": "test"},
            self.segments,
            self.clean_map,
        )
        self.assertIsNone(hallucinated)

        # Identical original and corrected -> rejected
        no_op = validate_correction(
            {"segment_id": 0, "original": "互動式圖表", "corrected": "互動式圖表", "reason": "punctuation"},
            self.segments,
            self.clean_map,
        )
        self.assertIsNone(no_op)

    def test_add_extracted_term_normalizes_alias_merges_and_rejects_ungrounded(self) -> None:
        registry: dict = {}
        ok = add_extracted_term(
            {
                "term_original": "合併欄位",
                "term_zh": "合併欄位",
                "explanation_vi": "Gộp nhiều ô trong Excel.",
                "segment_ids": [1],
            },
            self.index,
            self.segments,
            registry,
            self.clean_map,
        )
        self.assertTrue(ok)
        entry = registry["合併儲存格"]
        self.assertEqual(entry["term_zh"], "合併儲存格")
        self.assertEqual(entry["term_en"], "Merged Cells")
        self.assertIn("合併欄位", entry["term_originals"])
        self.assertEqual(entry["timestamps"], [48.02])

        # Term absent from all segments must be rejected
        rejected = add_extracted_term(
            {"term_original": "樞紐分析表", "term_zh": "樞紐分析表", "segment_ids": [0, 1, 2]},
            self.index,
            self.segments,
            registry,
            self.clean_map,
        )
        self.assertFalse(rejected)


if __name__ == "__main__":
    unittest.main()
