"""Unit tests for Phase 2 SQLite persistence (app/database.py) and thesis CER/Punctuation/Term evaluator (scripts/evaluate_cer.py)."""
from __future__ import annotations

import csv
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import (
    export_glossary_csv,
    get_lecture,
    init_db,
    list_glossary,
    list_lectures,
    save_lecture,
    update_lecture_enhanced,
    upsert_glossary_terms,
)
from scripts.evaluate_cer import (
    evaluate_layer1_vs_layer2,
    write_evaluation_reports,
)


class DatabaseUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="studymate_db_test_"))
        self.db_path = self.tmp / "studymate_test.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_save_update_and_reload_lecture(self) -> None:
        asr_payload = {
            "file_name": "powerbi_week1.wav",
            "language": {"code": "zh", "probability": 0.99},
            "timing": {"audio_duration_seconds": 120.5},
            "segments": [{"start": 0.0, "end": 4.2, "text": "今天介紹 Power BI 資料表"}],
        }
        lec_id = save_lecture(asr_payload, title="Bài 1: Power BI", db_path=self.db_path)
        self.assertGreater(lec_id, 0)

        items = list_lectures(db_path=self.db_path)
        self.assertEqual(len(items), 1)
        self.assertFalse(items[0]["has_enhanced"])

        enh_payload = {
            "course_name": "商業智慧與 Power BI",
            "layer1_raw_text": "今天介紹 Power BI 資料表",
            "layer2_clean_text": "今天介紹 Power BI 資料表。",
            "segments": [{"id": 0, "start": 0.0, "end": 4.2, "text_raw": "今天介紹 Power BI 資料表", "text_clean": "今天介紹 Power BI 資料表。"}],
            "corrections": [],
            "terms": [{"term_zh": "資料表", "term_en": "Data Table", "pinyin": "zī liào biǎo", "meaning_vi": "Bảng dữ liệu", "occurrence_count": 2}],
        }
        ok = update_lecture_enhanced(lec_id, enh_payload, db_path=self.db_path)
        self.assertTrue(ok)

        reloaded = get_lecture(lec_id, db_path=self.db_path)
        self.assertIsNotNone(reloaded)
        assert reloaded is not None
        self.assertEqual(reloaded["title"], "Bài 1: Power BI")
        self.assertEqual(reloaded["enhanced"]["layer2_clean_text"], "今天介紹 Power BI 資料表。")

    def test_glossary_accumulation_and_csv_export(self) -> None:
        segs = [{"text_clean": "檢查表格四周不要有任何的合併儲存格。"}]
        terms_session1 = [
            {
                "term_zh": "合併儲存格",
                "term_originals": ["合併欄位"],
                "term_en": "Merged Cells",
                "pinyin": "hé bìng chǔ cún gé",
                "meaning_vi": "Ô được gộp",
                "explanation_vi": "Nhiều ô Excel gộp thành một ô.",
                "occurrence_count": 2,
            }
        ]
        upsert_glossary_terms(terms_session1, segs, db_path=self.db_path)
        # Second lecture accumulates occurrence_count (2 + 3 = 5)
        upsert_glossary_terms(
            [{"term_zh": "合併儲存格", "occurrence_count": 3}],
            segs,
            db_path=self.db_path,
        )

        glossary = list_glossary(db_path=self.db_path)
        self.assertEqual(len(glossary), 1)
        self.assertEqual(glossary[0]["occurrence_count"], 5)
        self.assertIn("合併儲存格", glossary[0]["example_sentence"])

        csv_content = export_glossary_csv(db_path=self.db_path)
        self.assertTrue(csv_content.startswith("\ufeff"))
        rows = list(csv.reader(csv_content.lstrip("\ufeff").splitlines()))
        self.assertEqual(rows[0][0], "term_zh")
        self.assertEqual(rows[1][0], "合併儲存格")
        self.assertEqual(rows[1][6], "5")


class EvaluateCerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="studymate_cer_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_layer2_improves_cer_punctuation_and_domain_terms_and_exports_md_csv(self) -> None:
        ref = "今天我們使用 Power BI 建立直條圖，並且檢查合併儲存格。"
        layer1 = "今天我們使用 Power BI 建立紙條圖並且檢查合併欄位"
        layer2 = "今天我們使用 Power BI 建立直條圖，並且檢查合併儲存格。"
        glossary = [
            {"zh": "Power BI", "en": "Power BI"},
            {"zh": "直條圖", "en": "Column Chart"},
            {"zh": "合併儲存格", "en": "Merged Cells", "aliases": ["合併欄位"]},
        ]

        rows, summary = evaluate_layer1_vs_layer2(ref, layer1, layer2, glossary, opencc_config="s2twp")
        r1, r2 = rows
        self.assertGreater(r1["CER_Percent"], r2["CER_Percent"])
        self.assertEqual(r2["CER_Percent"], 0.0)
        self.assertEqual(r1["PunctRecall_Percent"], 0.0)
        self.assertEqual(r2["PunctRecall_Percent"], 100.0)
        self.assertLess(r1["DomainTermAccuracy_Percent"], r2["DomainTermAccuracy_Percent"])
        self.assertEqual(r2["DomainTermAccuracy_Percent"], 100.0)
        self.assertGreater(summary["cer_relative_reduction_percent"], 0.0)

        out_md = self.tmp / "report.md"
        out_csv = self.tmp / "report.csv"
        write_evaluation_reports(rows, summary, out_md, out_csv, ref_name="synthetic_ref.txt")
        self.assertTrue(out_md.is_file() and out_md.stat().st_size > 0)
        self.assertTrue(out_csv.is_file() and out_csv.stat().st_size > 0)
        self.assertIn("Domain Term Accuracy", out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
