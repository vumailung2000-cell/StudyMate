import csv
import tempfile
import unittest
from pathlib import Path

from opencc import OpenCC

from scripts.evaluate_cer import (
    compute_mixed_error_rate,
    evaluate_layer1_vs_layer2,
    tokenize_for_mer,
    write_evaluation_reports,
)


class TestMixedErrorRate(unittest.TestCase):
    def setUp(self):
        self.converter = OpenCC("s2twp")

    def test_tokenize_for_mer_splits_cjk_chars_and_english_words(self):
        tokens = tokenize_for_mer("我們使用 Power BI 與 SQL 2026 查詢！", self.converter)
        self.assertEqual(
            tokens,
            ["我", "們", "使", "用", "power", "bi", "與", "sql", "2026", "查", "詢"],
        )

    def test_compute_mer_code_switching_powerbi_sql(self):
        ref = "使用 Power BI 進行 SQL 查詢"
        # 1 English word substitution ("sql" -> "sequel") out of 7 mixed tokens: 使 用 power bi 進 行 sql 查 詢 (9 tokens)
        hyp = "使用 Power BI 進行 sequel 查詢"
        mer = compute_mixed_error_rate(ref, hyp, self.converter)
        self.assertEqual(mer["mer_ref_tokens"], 9)
        self.assertEqual(mer["mer_substitutions"], 1)
        self.assertEqual(mer["mer_deletions"], 0)
        self.assertEqual(mer["mer_insertions"], 0)
        self.assertAlmostEqual(mer["mer_percent"], round(1 / 9 * 100.0, 2))

    def test_reports_include_mer_and_keep_legacy_columns(self):
        ref = "今天介紹 Power BI 與 SQL 查詢，建立直條圖。"
        l1 = "今天介紹 power bi 與 sequel 查詢 建立紙條圖"
        l2 = "今天介紹 Power BI 與 SQL 查詢，建立直條圖。"
        glossary = [{"zh": "直條圖", "en": "Column Chart", "aliases": ["紙條圖"]}]

        rows, summary = evaluate_layer1_vs_layer2(ref, l1, l2, glossary)
        self.assertGreater(rows[0]["MER_Percent"], 0.0)
        self.assertEqual(rows[1]["MER_Percent"], 0.0)
        self.assertEqual(summary["mer_relative_reduction_percent"], 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "eval.md"
            out_csv = Path(tmp) / "eval.csv"
            write_evaluation_reports(rows, summary, out_md, out_csv)

            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("MER (%)", md_text)
            self.assertIn("CER (%)", md_text)
            self.assertIn("KER (%)", md_text)
            self.assertIn("Punctuation F1 (%)", md_text)
            self.assertIn("Domain Term Accuracy (%)", md_text)

            with out_csv.open("r", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                fields = set(reader.fieldnames or [])
                for required_col in (
                    "CER_Percent",
                    "MER_Percent",
                    "KER_Percent",
                    "PunctF1_Percent",
                    "DomainTermAccuracy_Percent",
                ):
                    self.assertIn(required_col, fields)


if __name__ == "__main__":
    unittest.main()
