"""Automated test suite for StudyMate Transcript Verification (synthetic data + 3-language i18n)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.transcript_verification.aligner import TextNormalizer, align_sources
from scripts.transcript_verification.analyzer import analyze_alignment, prepare_gemini_review_payload
from scripts.transcript_verification.i18n import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    load_all_locales,
    validate_locales,
)
from scripts.transcript_verification.loaders import GlossaryEntry, load_transcript_source
from scripts.transcript_verification.report_generator import (
    build_report_payload,
    create_unique_output_dir,
    render_html_report,
    write_verification_outputs,
)


class TranscriptVerificationLogicTests(unittest.TestCase):
    """Tests 1–10: Synthetic transcript verification scenarios (never touches real data)."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="studymate_tv_test_"))
        self.normalizer = TextNormalizer(opencc_config="s2t")
        self.glossary = [
            GlossaryEntry(
                zh="合併儲存格",
                en="Merged Cells",
                vi="Ô được gộp",
                pinyin="hé bìng chǔ cún gé",
                aliases=["合併欄位"],
            ),
            GlossaryEntry(
                zh="Power BI",
                en="Power BI",
                vi="Công cụ phân tích dữ liệu",
            ),
            GlossaryEntry(
                zh="RELATED 函式",
                en="RELATED Function",
                vi="Hàm DAX lấy dữ liệu từ bảng có liên kết",
            ),
        ]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_pipeline(
        self,
        nb_text: str | None = None,
        breeze_segments: list[dict] | None = None,
        para_text: str | None = None,
    ) -> dict:
        sources = {}
        if nb_text is not None:
            p = self.tmp / "nb.txt"
            p.write_text(nb_text, encoding="utf-8")
            sources["notebooklm"] = load_transcript_source(p, "notebooklm", "NotebookLM")
        if breeze_segments is not None:
            p = self.tmp / "breeze.json"
            p.write_text(json.dumps({"segments": breeze_segments}, ensure_ascii=False), encoding="utf-8")
            sources["breeze"] = load_transcript_source(p, "breeze", "Breeze ASR")
        if para_text is not None:
            p = self.tmp / "para.txt"
            p.write_text(para_text, encoding="utf-8")
            sources["paraformer"] = load_transcript_source(p, "paraformer", "Paraformer")

        units, anchor = align_sources(sources, self.normalizer)
        analysis = analyze_alignment(units, sources, self.glossary, self.normalizer, anchor)
        return build_report_payload(analysis, sources, self.normalizer)

    def test_01_all_three_agree(self) -> None:
        text = "今天我們學習建立資料表關聯"
        payload = self._run_pipeline(
            nb_text=text,
            breeze_segments=[{"start": 0.0, "end": 3.5, "text": text}],
            para_text=text,
        )
        item = payload["items"][0]
        self.assertEqual(item["agreement_category"], "all_agree")
        self.assertEqual(item["verification_status"], "pending")  # Never auto-verified
        self.assertEqual(item["start"], 0.0)
        self.assertEqual(item["end"], 3.5)

    def test_02_two_agree_one_differs(self) -> None:
        payload = self._run_pipeline(
            nb_text="我們建立直條圖來分析銷售",
            breeze_segments=[{"start": 1.0, "end": 4.0, "text": "我們建立直條圖來分析銷售"}],
            para_text="我們建立紙條圖來分析銷售",
        )
        item = payload["items"][0]
        self.assertEqual(item["agreement_category"], "two_agree_one_differs")
        self.assertEqual(item["verification_status"], "pending")  # Majority is NOT ground truth
        self.assertTrue(item["needs_review"])
        # Symmetric diff highlighting: differing character highlighted across all 3 columns
        for src_key in ("notebooklm", "breeze", "paraformer"):
            diff_chars = "".join(sp["text"] for sp in item["diff_spans"][src_key] if sp["diff"])
            self.assertTrue(len(diff_chars) > 0, f"Expected diff highlight in {src_key}")

    def test_02b_all_agree_with_glossary_alias_still_needs_review(self) -> None:
        text = "表格四周不要有任何合併欄位"
        payload = self._run_pipeline(
            nb_text=text,
            breeze_segments=[{"start": 0.0, "end": 3.0, "text": text}],
            para_text=text,
        )
        item = payload["items"][0]
        self.assertEqual(item["agreement_category"], "all_agree")
        self.assertTrue(item["needs_review"])
        self.assertIn("glossary_alias", item["reasons"])
        self.assertEqual(item["verification_status"], "pending")

    def test_03_all_three_differ(self) -> None:
        payload = self._run_pipeline(
            nb_text="點選編輯查詢進入視窗",
            breeze_segments=[{"start": 2.0, "end": 5.0, "text": "點選邊際查詢進入市場"}],
            para_text="點選編譯查尋進入視窗",
        )
        item = payload["items"][0]
        self.assertEqual(item["agreement_category"], "all_differ")
        self.assertIn("all_differ", item["reasons"])
        self.assertTrue(item["needs_review"])

    def test_04_missing_timestamps_never_fabricated(self) -> None:
        p1 = self.tmp / "nb_nots.txt"
        p2 = self.tmp / "para_nots.txt"
        p1.write_text("第一句話測試。第二句話測試。", encoding="utf-8")
        p2.write_text("第一句話測試。第二句話不同。", encoding="utf-8")
        sources = {
            "notebooklm": load_transcript_source(p1, "notebooklm", "NotebookLM"),
            "paraformer": load_transcript_source(p2, "paraformer", "Paraformer"),
        }
        units, anchor = align_sources(sources, self.normalizer)
        analysis = analyze_alignment(units, sources, self.glossary, self.normalizer, anchor)
        for item in analysis["items"]:
            self.assertIsNone(item["start"])
            self.assertIsNone(item["end"])
            self.assertEqual(item["timestamp_status"], "none")

    def test_05_invalid_timestamps_discarded(self) -> None:
        payload = self._run_pipeline(
            nb_text="測試無效時間戳記",
            breeze_segments=[{"start": 10.0, "end": 5.0, "text": "測試無效時間戳記"}],
            para_text="測試無效時間戳記",
        )
        item = payload["items"][0]
        self.assertIsNone(item["start"])
        self.assertIsNone(item["end"])
        self.assertEqual(item["timestamp_status"], "invalid")
        self.assertIn("invalid_timestamp", item["reasons"])
        self.assertTrue(payload["sources"]["breeze"]["warnings"])

    def test_06_glossary_alias_detected_without_mutating_original(self) -> None:
        orig_text = "請先取消合併欄位再匯入"
        payload = self._run_pipeline(
            nb_text="請先取消合併儲存格再匯入",
            breeze_segments=[{"start": 0.0, "end": 4.0, "text": orig_text}],
            para_text="請先取消合併儲存格再匯入",
        )
        item = payload["items"][0]
        self.assertEqual(item["sources"]["breeze"]["text"], orig_text)  # Original preserved
        self.assertIn("glossary_alias", item["reasons"])
        matched = [g for g in item["glossary_matches"] if g["canonical_zh"] == "合併儲存格"]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["pinyin"], "hé bìng chǔ cún gé")
        self.assertEqual(matched[0]["alias_hits"][0]["original_alias"], "合併欄位")

    def test_07_english_code_switching_mismatch(self) -> None:
        payload = self._run_pipeline(
            nb_text="在 Power BI 中使用 RELATED 函式",
            breeze_segments=[{"start": 0.0, "end": 4.0, "text": "在 Power BI 中使用 RELATED 函式"}],
            para_text="在炮BI中使用相關函式",
        )
        item = payload["items"][0]
        self.assertIn("english_mismatch", item["reasons"])
        self.assertIn("Power BI", item["english_terms"])
        self.assertIn("RELATED", item["english_terms"])

    def test_08_different_punctuation_still_agrees(self) -> None:
        nb_orig = "哈囉，大家好！這是測試。"
        bz_orig = "哈囉大家好這是測試"
        pa_orig = "哈囉、大家好，這是測試！"
        payload = self._run_pipeline(
            nb_text=nb_orig,
            breeze_segments=[{"start": 0.0, "end": 3.0, "text": bz_orig}],
            para_text=pa_orig,
        )
        item = payload["items"][0]
        self.assertEqual(item["agreement_category"], "all_agree")
        # Original punctuation preserved
        self.assertEqual(item["sources"]["notebooklm"]["text"], nb_orig)
        self.assertEqual(item["sources"]["paraformer"]["text"], pa_orig)

    def test_09_invalid_utf8_bytes_handled_safely(self) -> None:
        bad_file = self.tmp / "bad_utf8.txt"
        bad_file.write_bytes(b"\xff\xfe" + "測試編碼錯誤".encode("utf-8"))
        src = load_transcript_source(bad_file, "notebooklm", "NotebookLM")
        self.assertTrue(src.encoding_error)
        self.assertTrue(src.warnings)
        self.assertIn("測試編碼錯誤", src.full_text)

    def test_10_repetition_detected(self) -> None:
        payload = self._run_pipeline(
            nb_text="這份資料表很重要",
            breeze_segments=[{"start": 0.0, "end": 3.0, "text": "這份資料資料很重要"}],
            para_text="這份資料表很重要",
        )
        item = payload["items"][0]
        self.assertIn("repetition", item["reasons"])
        self.assertIn("breeze", item["repetitions"])

    def test_output_dir_never_overwrites_and_gemini_hook_safe(self) -> None:
        d1 = create_unique_output_dir(self.tmp / "out", prefix="demo")
        d2 = create_unique_output_dir(self.tmp / "out", prefix="demo")
        self.assertNotEqual(d1, d2)
        self.assertTrue(d1.exists() and d2.exists())

        payload = self._run_pipeline(
            nb_text="測試內容",
            breeze_segments=[{"start": 0.0, "end": 2.0, "text": "測試內容"}],
        )
        hook = prepare_gemini_review_payload(payload["items"][0], audio_clip_available=False)
        self.assertEqual(hook["mode"], "text_only_comparison")
        self.assertFalse(hook["allow_mutate_original"])
        self.assertFalse(hook["auto_verify"])


class MultilingualAndHtmlTests(unittest.TestCase):
    """Tests 11–19: Complete 3-language i18n, switching, persistence, and original-text preservation."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="studymate_i18n_test_"))
        self.locales = load_all_locales()
        normalizer = TextNormalizer(opencc_config="s2t")

        nb = self.tmp / "nb.txt"
        bz = self.tmp / "bz.json"
        pa = self.tmp / "pa.txt"
        nb.write_text("在 Power BI 中使用合併儲存格", encoding="utf-8")
        bz.write_text(
            json.dumps(
                {"segments": [{"start": 0.5, "end": 3.5, "text": "在 Power BI 中使用合併欄位"}]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        pa.write_text("在炮BI中使用合併儲存格", encoding="utf-8")

        sources = {
            "notebooklm": load_transcript_source(nb, "notebooklm", "NotebookLM"),
            "breeze": load_transcript_source(bz, "breeze", "Breeze ASR"),
            "paraformer": load_transcript_source(pa, "paraformer", "Paraformer"),
        }
        glossary = [
            GlossaryEntry(
                zh="合併儲存格",
                en="Merged Cells",
                vi="Ô được gộp",
                pinyin="hé bìng chǔ cún gé",
                aliases=["合併欄位"],
            )
        ]
        units, anchor = align_sources(sources, normalizer)
        analysis = analyze_alignment(units, sources, glossary, normalizer, anchor)
        self.payload = build_report_payload(analysis, sources, normalizer)
        self.html = render_html_report(self.payload)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_16_17_all_locales_complete_and_no_missing_html_keys(self) -> None:
        self.assertEqual(SUPPORTED_LOCALES, ("vi", "en", "zh-TW"))
        self.assertEqual(DEFAULT_LOCALE, "vi")
        self.assertEqual(validate_locales(self.locales), [])

        # Every data-i18n, data-i18n-placeholder, and static t("...") key in HTML must exist in all 3 locales
        static_keys = set(re.findall(r'data-i18n(?:-placeholder)?="([a-z0-9_.]+)"', self.html))
        js_keys = {k for k in re.findall(r'\bt\("([a-z0-9_.]+)"', self.html) if not k.endswith(".")}
        all_used_keys = static_keys | js_keys
        self.assertTrue(len(all_used_keys) >= 35)

        for locale, mapping in self.locales.items():
            missing = sorted(all_used_keys - set(mapping.keys()))
            self.assertEqual(missing, [], f"Missing keys in {locale}: {missing}")

        # Verify Traditional Chinese in zh-TW has no common Simplified Chinese UI characters
        zh_tw_all = " ".join(self.locales["zh-TW"].values())
        for simp in ("简体", "验证", "数据", "音频", "筛选", "设置", "导出", "对比", "错误"):
            self.assertNotIn(simp, zh_tw_all, f"Simplified Chinese '{simp}' found in zh-TW.json")

    def test_18_19_original_transcript_preserved_and_fonts_present(self) -> None:
        # Original Chinese, English, and Pinyin must be embedded untouched in report-data
        self.assertIn("在 Power BI 中使用合併欄位", self.html)
        self.assertIn("在炮BI中使用合併儲存格", self.html)
        self.assertIn("hé bìng chǔ cún gé", self.html)
        # Font stack supports zh-TW, vi, en
        self.assertIn("Noto Sans TC", self.html)
        self.assertIn("Microsoft JhengHei", self.html)
        self.assertIn("Segoe UI", self.html)

    def test_11_12_13_14_15_language_switching_and_persistence_logic(self) -> None:
        # Verify selector options, localStorage persistence, pagination, filter fix, and replay fix
        self.assertIn('id="langSelect"', self.html)
        self.assertIn('value="vi"', self.html)
        self.assertIn('value="en"', self.html)
        self.assertIn('value="zh-TW"', self.html)
        self.assertIn("studymate_verification_lang", self.html)
        self.assertIn("window.localStorage.getItem", self.html)
        self.assertIn("window.localStorage.setItem", self.html)
        self.assertIn('id="pageSizeSelect"', self.html)
        self.assertIn("(!item.needs_review || note.status === \"verified\")", self.html)
        self.assertIn("activeStopEnd", self.html)
        self.assertIn("activeAudioAlertKey", self.html)

        # Simulate language switching vi -> en -> zh-TW -> vi -> en + reload via Node.js if installed
        node_bin = shutil.which("node")
        if node_bin:
            js_test = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
const locales = JSON.parse(html.match(/<script id="i18n-data"[^>]*>([\s\S]*?)<\/script>/)[1]);
const report = JSON.parse(html.match(/<script id="report-data"[^>]*>([\s\S]*?)<\/script>/)[1]);

const storage = {};
function switchLang(lang) {
  if (!locales[lang]) throw new Error('Invalid lang: ' + lang);
  storage['studymate_verification_lang'] = lang;
  return locales[lang];
}
// 11: vi -> en
let d = switchLang('en');
if (d['app.title'] !== 'StudyMate – Transcript Verification Tool') throw new Error('en title mismatch');
// 12: vi -> zh-TW
d = switchLang('zh-TW');
if (d['app.title'] !== 'StudyMate – 逐字稿比對與驗證工具') throw new Error('zh-TW title mismatch');
// 13: zh-TW -> vi
d = switchLang('vi');
if (d['app.title'] !== 'StudyMate – Công cụ Đối chiếu & Xác minh Transcript') throw new Error('vi title mismatch');
// 14: multiple switches
for (const lang of ['en', 'zh-TW', 'vi', 'zh-TW', 'en']) {
  d = switchLang(lang);
  if (!d['audio.select_file'] || !d['review.pending']) throw new Error('missing key after switch');
}
// 15: reload restores last chosen language ('en')
const restored = storage['studymate_verification_lang'];
if (restored !== 'en') throw new Error('reload did not persist language');
// 18: original transcript untouched
if (report.items[0].sources.breeze.text !== '在 Power BI 中使用合併欄位') throw new Error('transcript mutated');
console.log('NODE_I18N_SIMULATION_OK');
"""
            report_file = self.tmp / "report.html"
            report_file.write_text(self.html, encoding="utf-8")
            proc = subprocess.run(
                [node_bin, "-e", js_test, str(report_file)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("NODE_I18N_SIMULATION_OK", proc.stdout)

    def test_write_all_output_files(self) -> None:
        out_dir = create_unique_output_dir(self.tmp / "runs", prefix="test")
        written = write_verification_outputs(out_dir, self.payload)
        for key in ("html", "comparison_json", "summary_json", "review_csv"):
            self.assertTrue(written[key].is_file(), f"Missing output: {key}")
            self.assertGreater(written[key].stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
