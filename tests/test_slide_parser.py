import gc
import io
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pptx import Presentation
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app import database
from app.main import app
from app.slide_parser import (
    build_slide_rag_context,
    extract_keywords_from_slides,
    extract_text_from_slide_bytes,
)


def _make_sample_pptx_bytes() -> bytes:
    prs = Presentation()
    layout = prs.slide_layouts[1]  # Title and Content

    # Slide 1: Simplified Chinese + English domain terms + table + speaker notes
    s1 = prs.slides.add_slide(layout)
    s1.shapes.title.text = "Power BI 数据可视化与 ETL 流程"
    s1.placeholders[1].text = "使用 Power Query 清理资料表\n处理合并单元格与资料型别"
    table_shape = s1.shapes.add_table(2, 2, 0, 0, 1000000, 500000)
    table_shape.table.cell(0, 0).text = "指标"
    table_shape.table.cell(0, 1).text = "KPI"
    table_shape.table.cell(1, 0).text = "销售总额"
    table_shape.table.cell(1, 1).text = "DAX"
    s1.notes_slide.notes_text_frame.text = "讲者备注：介绍软件界面与 Power Query"

    # Slide 2: Empty slide (should be skipped while preserving page numbering)
    prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # Slide 3: Traditional Chinese + DAX
    s3 = prs.slides.add_slide(layout)
    s3.shapes.title.text = "DAX 函式與新增量值"
    s3.placeholders[1].text = "RELATED 函式與 SUM 函式計算銷售總額\n搭配交叉分析篩選器建立儀表板"

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_sample_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a minimal valid multi-page PDF in memory using pypdf."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestSlideParser(unittest.TestCase):
    def test_extract_pptx_bytes_and_opencc_normalization(self) -> None:
        pptx_bytes = _make_sample_pptx_bytes()
        pages = extract_text_from_slide_bytes(pptx_bytes, "lecture_01.PPTX")

        self.assertEqual([p["page"] for p in pages], [1, 3])
        self.assertIn("Power BI", pages[0]["text"])
        self.assertIn("Power Query", pages[0]["text"])
        self.assertIn("KPI", pages[0]["text"])
        self.assertIn("DAX", pages[0]["text"])
        # OpenCC s2twp converts Simplified -> Taiwan Traditional
        self.assertIn("資料視覺化", pages[0]["text"])
        self.assertIn("軟體", pages[0]["text"])
        self.assertIn("交叉分析篩選器", pages[1]["text"])

    def test_extract_pdf_bytes(self) -> None:
        pdf_bytes = _make_sample_pdf_bytes(
            [
                "Power Query ETL Pipeline Overview",
                "DAX Measures and KPI Dashboard",
            ]
        )
        pages = extract_text_from_slide_bytes(pdf_bytes, "slides.pdf")

        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]["page"], 1)
        self.assertIn("Power Query", pages[0]["text"])
        self.assertEqual(pages[1]["page"], 2)
        self.assertIn("DAX", pages[1]["text"])
        self.assertIn("KPI", pages[1]["text"])

    def test_extract_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            extract_text_from_slide_bytes(b"", "empty.pdf")
        with self.assertRaises(ValueError):
            extract_text_from_slide_bytes(b"hello", "notes.docx")

    def test_extract_keywords_from_slides(self) -> None:
        pages = [
            {
                "page": 1,
                "text": "商業智慧與 Power BI\n利用 Power Query 進行 ETL 資料清理與資料視覺化",
            },
            {
                "page": 2,
                "text": "DAX 語法與 KPI 指標\n透過 DAX 新增量值計算銷售總額並建立儀表板",
            },
            {
                "page": 3,
                "text": "資料視覺化圖表設計\n使用交叉分析篩選器與堆疊直條圖呈現 KPI 與銷售總額",
            },
        ]

        keywords = extract_keywords_from_slides(pages, max_terms=15)
        self.assertGreater(len(keywords), 0)
        self.assertLessEqual(len(keywords), 15)

        for expected in ("Power BI", "Power Query", "DAX", "KPI", "ETL", "資料視覺化", "銷售總額"):
            self.assertIn(expected, keywords)

        self.assertEqual(extract_keywords_from_slides([], max_terms=10), [])
        self.assertEqual(len(extract_keywords_from_slides(pages, max_terms=3)), 3)

    def test_build_slide_rag_context(self) -> None:
        pages = [
            {"page": 1, "text": "課程簡介與 Power BI 安裝\n介紹商業智慧軟體介面"},
            {"page": 2, "text": "Power Query 與 ETL 步驟\n移除空白列、分割欄位與合併儲存格處理"},
            {"page": 3, "text": "DAX 函式實作\n使用 RELATED 函式與 SUM 函式計算銷售總額"},
            {"page": 4, "text": "視覺化圖表與交叉分析篩選器\n製作堆疊直條圖與儀表板"},
            {"page": 5, "text": "雲端發佈與權限管理\n將報表發佈至 Power BI Service"},
        ]

        # Query in Simplified Chinese should match Traditional Chinese slide 2
        ctx_zh = build_slide_rag_context(pages, "怎么用 Power Query 处理合并单元格和 ETL？", top_k=2)
        self.assertTrue(ctx_zh.startswith("[Slide 2]\n"))
        self.assertLessEqual(ctx_zh.count("[Slide "), 2)

        # Query about DAX should rank slide 3 first
        ctx_dax = build_slide_rag_context(pages, "RELATED 函式和 DAX 怎麼算銷售總額", top_k=2)
        self.assertTrue(ctx_dax.startswith("[Slide 3]\n"))

        # Unrelated or empty queries return empty string
        self.assertEqual(build_slide_rag_context(pages, "quantum entanglement xyzzy", top_k=3), "")
        self.assertEqual(build_slide_rag_context([], "DAX", top_k=3), "")


class TestSlideBackendAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_slides.db"
        self.orig_db_env = os.environ.get("STUDYMATE_DB_PATH")
        os.environ["STUDYMATE_DB_PATH"] = str(self.db_path)
        database.init_db(self.db_path)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        if self.orig_db_env is None:
            os.environ.pop("STUDYMATE_DB_PATH", None)
        else:
            os.environ["STUDYMATE_DB_PATH"] = self.orig_db_env
        gc.collect()
        self.tmp_dir.cleanup()

    def test_database_migrates_legacy_lectures_table(self) -> None:
        legacy_db = Path(self.tmp_dir.name) / "legacy.db"
        with closing(sqlite3.connect(str(legacy_db))) as conn:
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
            conn.commit()
        database.init_db(legacy_db)
        with closing(sqlite3.connect(str(legacy_db))) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(lectures)").fetchall()}
        self.assertIn("slide_pages_json", cols)
        self.assertIn("slide_keywords_json", cols)

    def test_slides_parse_endpoint_pptx_pdf_and_errors(self) -> None:
        pptx_bytes = _make_sample_pptx_bytes()
        resp = self.client.post(
            "/slides/parse",
            files={"file": ("week1.pptx", pptx_bytes, "application/vnd.openxmlformats-officedocument.presentationml.presentation")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["filename"], "week1.pptx")
        self.assertEqual(body["page_count"], 2)
        self.assertEqual([p["page"] for p in body["pages"]], [1, 3])
        self.assertIn("Power Query", body["keywords"])

        pdf_bytes = _make_sample_pdf_bytes(["Power Query ETL Pipeline", "DAX KPI Dashboard"])
        resp_pdf = self.client.post(
            "/slides/parse",
            files={"file": ("week1.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(resp_pdf.status_code, 200)
        self.assertEqual(resp_pdf.json()["page_count"], 2)

        # Invalid extension -> 400
        resp_bad = self.client.post(
            "/slides/parse",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(resp_bad.status_code, 400)

        # Empty file -> 400
        resp_empty = self.client.post(
            "/slides/parse",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        self.assertEqual(resp_empty.status_code, 400)

    def test_enhance_with_slide_keywords_and_ask_with_slide_rag(self) -> None:
        captured_prompts: list[str] = []

        def fake_call_gemini(_client, _model, prompt, retries=2):
            captured_prompts.append(prompt)
            if "【學生問題】" in prompt:
                return {
                    "answer": "Power Query 用於 ETL 資料清理 [00:05] [Slide 2]。",
                    "citations": [{"timestamp": "00:05", "quote": "今天介紹 Power Query 與 ETL 流程"}],
                }
            return {
                "segments": [{"id": 0, "text_clean": "今天介紹 Power Query 與 ETL 流程。"}],
                "corrections": [],
                "terms": [
                    {
                        "term_original": "Power Query",
                        "term_zh": "Power Query",
                        "pinyin": "",
                        "term_en": "Power Query",
                        "meaning_vi": "Công cụ tiền xử lý dữ liệu ETL",
                        "explanation_vi": "Dùng để làm sạch dữ liệu trước khi đưa vào Power BI.",
                        "segment_ids": [0],
                    }
                ],
            }

        slide_pages = [
            {"page": 1, "text": "商業智慧課程導論"},
            {"page": 2, "text": "Power Query 與 ETL 資料清理步驟\n移除空白列並處理合併儲存格"},
        ]

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-dummy-key"}), patch(
            "app.llm_postprocess.genai.Client", return_value=object()
        ), patch("app.llm_postprocess.call_gemini_json", side_effect=fake_call_gemini):
            # 1. POST /enhance with slide_keywords + slide_pages
            resp_enh = self.client.post(
                "/enhance",
                json={
                    "segments": [{"start": 5.0, "end": 12.0, "text": "今天介紹 Power Query 與 ETL 流程"}],
                    "slide_keywords": ["ETL", "Power Query", "星狀結構"],
                    "slide_pages": slide_pages,
                    "title": "Power BI Slide Demo",
                },
            )
            self.assertEqual(resp_enh.status_code, 200)
            enh_data = resp_enh.json()
            lecture_id = enh_data["lecture_id"]
            self.assertIn("星狀結構", captured_prompts[0])

            # Confirm slides persisted in SQLite
            saved = database.get_lecture(lecture_id, self.db_path)
            self.assertIsNotNone(saved)
            self.assertEqual(len(saved["slide_pages"]), 2)
            self.assertIn("星狀結構", saved["slide_keywords"])

            # 2. POST /ask with explicit slide_pages
            resp_ask_direct = self.client.post(
                "/ask",
                json={
                    "question": "Power Query 在 ETL 步驟做什麼？",
                    "segments": enh_data["segments"],
                    "slide_pages": slide_pages,
                    "ui_lang": "vi",
                },
            )
            self.assertEqual(resp_ask_direct.status_code, 200)
            ask_body = resp_ask_direct.json()
            self.assertTrue(ask_body["slide_context_used"])
            self.assertIn("[00:05]", ask_body["answer"])
            self.assertIn("[Slide 2]", ask_body["answer"])
            self.assertIn("【相關投影片內容（Slide RAG）】", captured_prompts[1])
            self.assertIn("[Slide 2]", captured_prompts[1])

            # 3. POST /ask using only lecture_id (auto-loads saved slide_pages from SQLite)
            resp_ask_db = self.client.post(
                "/ask",
                json={
                    "question": "Power Query 在 ETL 步驟做什麼？",
                    "lecture_id": lecture_id,
                    "ui_lang": "vi",
                },
            )
            self.assertEqual(resp_ask_db.status_code, 200)
            self.assertTrue(resp_ask_db.json()["slide_context_used"])
            self.assertIn("[Slide 2]", captured_prompts[2])


if __name__ == "__main__":
    unittest.main()
