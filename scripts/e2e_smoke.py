"""Lightweight headless Playwright E2E smoke suite for StudyMate Web UI.

Usage:
    .\.venv\Scripts\python.exe scripts/e2e_smoke.py
    .\.venv\Scripts\python.exe scripts/e2e_smoke.py --only i18n
    .\.venv\Scripts\python.exe scripts/e2e_smoke.py --only slide_upload --file path/to/deck.pptx
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import shutil
import sys
import urllib.error
import urllib.request
from typing import Any

from playwright.sync_api import Page, sync_playwright
from pptx import Presentation
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / "tmp_e2e"
ALL_CASES = (
    "responsive_mascots",
    "i18n",
    "slide_upload",
    "transcript_search",
    "enhance",
    "ask_citation",
    "summarize_history",
    "text_mode_md",
    "console_net",
)


def _create_sample_pptx(dest: Path) -> Path:
    prs = Presentation()
    layout = prs.slide_layouts[1]

    s1 = prs.slides.add_slide(layout)
    s1.shapes.title.text = "Power BI 資料視覺化與 ETL 流程"
    s1.placeholders[1].text = "利用 Power Query 清理資料表並處理合併儲存格"

    s2 = prs.slides.add_slide(layout)
    s2.shapes.title.text = "DAX 函式與 KPI 指標設計"
    s2.placeholders[1].text = "使用 DAX 函式 SUMX 與 RELATED 計算年度毛利率 KPI = 42.5%"

    buf = io.BytesIO()
    prs.save(buf)
    dest.write_bytes(buf.getvalue())
    return dest


def _create_sample_pdf(dest: Path) -> Path:
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in (
        "Power BI and Power Query ETL Data Cleaning",
        "DAX Formula SUMX KPI Gross Margin 42.5 percent",
    ):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    dest.write_bytes(buf.getvalue())
    return dest


def _delete_lecture_http(base_url: str, lecture_id: int) -> int:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/lectures/{lecture_id}",
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


def _check_server_alive(base_url: str) -> None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=5) as resp:
            if resp.status != 200:
                raise RuntimeError(f"/health returned HTTP {resp.status}")
    except Exception as exc:
        raise RuntimeError(
            f"StudyMate server not reachable at {base_url}. Start uvicorn on port 8000 first ({exc})."
        ) from exc


def _ensure_demo_and_slides(page: Page, slide_path: Path) -> None:
    has_segs = page.evaluate("Boolean(asrData && asrData.segments && asrData.segments.length)")
    if not has_segs:
        with page.expect_response(lambda r: "/demo-sample" in r.url, timeout=15000) as r_info:
            page.locator('button[onclick="loadDemo()"]').first.click()
        assert r_info.value.status == 200, f"/demo-sample HTTP {r_info.value.status}"
    # Keep 3 short segments so real Gemini calls stay fast and low-token
    page.evaluate(
        """() => {
            if (asrData && Array.isArray(asrData.segments)) {
                asrData.segments = asrData.segments.slice(0, 3);
                asrData.file_name = "e2e_smoke_test.wav";
            }
        }"""
    )

    has_slides = page.evaluate("Boolean(Array.isArray(slidePages) && slidePages.length > 0)")
    if not has_slides:
        with page.expect_response(lambda r: "/slides/parse" in r.url, timeout=15000) as r_info:
            page.set_input_files("#slideFile", str(slide_path))
        assert r_info.value.status == 200, f"/slides/parse HTTP {r_info.value.status}"
        page.wait_for_function("Array.isArray(slidePages) && slidePages.length > 0", timeout=5000)


def test_responsive_mascots(page: Page) -> str:
    # Verify all 3 brand mascots are rendered and loaded cleanly (naturalWidth > 0)
    page.wait_for_function(
        """() => {
            const imgs = Array.from(document.querySelectorAll('img'));
            const required = ['mascot_avatar.png', 'mascot_center.png', 'mascot_terms.png'];
            return required.every(name =>
                imgs.some(img => (img.getAttribute('src') || '').includes(name) && img.complete && img.naturalWidth > 0)
            );
        }""",
        timeout=10000,
    )

    checked: list[str] = []
    for label, vp in (("desktop", {"width": 1440, "height": 900}), ("mobile", {"width": 390, "height": 844})):
        page.set_viewport_size(vp)
        page.wait_for_timeout(120)
        metrics = page.evaluate(
            "() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth })"
        )
        assert metrics["sw"] <= metrics["iw"] + 2, (
            f"Horizontal overflow on {label} ({vp['width']}x{vp['height']}): "
            f"scrollWidth={metrics['sw']} > innerWidth={metrics['iw']}"
        )
        checked.append(f"{label}:{metrics['sw']}/{metrics['iw']}")

    page.set_viewport_size({"width": 1440, "height": 900})
    return f"PASS (3 mascots loaded, {', '.join(checked)})"


def test_i18n(page: Page, glossaries_body: dict[str, Any]) -> str:
    bad_token_re = re.compile(r"\b(undefined|NaN)\b")
    raw_key_re = re.compile(r"\b(slides|drawer|summary|action|upload|right|qa|glossary|transcript)\.[a-z0-9_]+\b")

    page.wait_for_function("Array.isArray(availableGlossaries) && availableGlossaries.length >= 3", timeout=10000)
    api_ids = {item.get("id") for item in (glossaries_body.get("glossaries") or []) if isinstance(item, dict)}
    opt_values = page.locator("#glossarySelect option").evaluate_all("els => els.map(e => e.value)")
    for required_id in ("powerbi", "database", "auto"):
        assert required_id in api_ids, f"GET /glossaries missing '{required_id}': {api_ids}"
        assert required_id in opt_values, f"#glossarySelect missing option '{required_id}': {opt_values}"

    glossary_i18n = {
        "vi": ("Từ điển chuyên ngành môn học", "thuật ngữ)", "✨ Tự động theo Slide & từ khóa"),
        "en": ("Course Domain Glossary", "terms)", "✨ Auto (Slides & Custom Keywords)"),
        "zh-TW": ("課程專業領域詞典", "個術語)", "✨ 自動模式（依投影片與補充關鍵字）"),
    }
    disclaimer_i18n = {
        "vi": "Lưu ý: Nội dung do AI hỗ trợ tạo ra chỉ mang tính tham khảo học tập — hãy luôn đối chiếu với bài giảng gốc và slide của giảng viên.",
        "en": "Note: AI-generated content is for study reference only — always verify against the original lecture and instructor's slides.",
        "zh-TW": "提醒：AI 生成內容僅供學習參考，請務必對照原課程逐字稿與授課投影片內容。",
    }

    # Verify favicon link & asset load cleanly (no 404 /favicon.ico)
    favicon_href = page.locator('link[rel="icon"]').first.get_attribute("href")
    assert favicon_href and "mascot_avatar.png" in favicon_href, f"Unexpected favicon href: {favicon_href}"
    fav_status = page.evaluate(
        "async (href) => (await fetch(href)).status",
        favicon_href,
    )
    assert fav_status == 200, f"Favicon {favicon_href} returned HTTP {fav_status}"

    for gid in ("database", "auto", "powerbi"):
        page.select_option("#glossarySelect", gid)
        assert page.evaluate("selectedGlossaryId") == gid, f"selectedGlossaryId != {gid}"

    page.click("#rTabQa")
    for lang in ("vi", "en", "zh-TW", "vi"):
        page.click(f'[data-lang-btn="{lang}"]')
        html_lang = page.evaluate("document.documentElement.lang")
        assert html_lang == lang, f"html.lang={html_lang} != {lang}"

        visible_text = page.evaluate("document.body.innerText")
        assert not bad_token_re.search(visible_text), f"Bad token in {lang} UI text"
        assert "null" not in visible_text.split(), f"Literal 'null' token in {lang} UI text"
        assert not raw_key_re.search(visible_text), f"Untranslated i18n key in {lang} UI text"

        exp_label, exp_suffix, exp_auto = glossary_i18n[lang]
        lbl_txt = page.locator('label[for="glossarySelect"]').inner_text().strip()
        assert lbl_txt == exp_label, f"{lang} glossary label '{lbl_txt}' != '{exp_label}'"
        for domain_id in ("powerbi", "database"):
            opt_txt = (page.locator(f'#glossarySelect option[value="{domain_id}"]').text_content() or "").strip()
            assert opt_txt.endswith(exp_suffix), f"{lang} option '{domain_id}' label '{opt_txt}' missing '{exp_suffix}'"
        auto_txt = (page.locator('#glossarySelect option[value="auto"]').text_content() or "").strip()
        assert auto_txt == exp_auto, f"{lang} auto option '{auto_txt}' != '{exp_auto}'"

        # Verify AI transparency disclaimer in both Q&A and Summary regions
        exp_disc = disclaimer_i18n[lang]
        qa_disc = page.locator('#panelQa [data-i18n="ai.disclaimer"]')
        sum_disc = page.locator('#summaryCard [data-i18n="ai.disclaimer"]')
        assert qa_disc.is_visible(), f"Q&A ai.disclaimer hidden in {lang}"
        assert qa_disc.inner_text().strip() == exp_disc, f"{lang} Q&A ai.disclaimer mismatch"
        assert (sum_disc.text_content() or "").strip() == exp_disc, f"{lang} Summary ai.disclaimer mismatch"

        for sel in ("#btnStart", "#btnEnhance", "#btnChooseSlide", "#btnSummarize", "#glossarySelect", "#transcriptSearchInput"):
            loc = page.locator(sel)
            assert loc.is_visible(), f"{sel} hidden in {lang}"
            box = loc.bounding_box()
            assert box and box["width"] > 20 and box["height"] > 20, f"{sel} collapsed layout in {lang}"
    page.click("#rTabTerms")

    return "PASS (vi/en/zh-TW clean, favicon+disclaimer ok, glossaries=powerbi/database/auto)"


def test_slide_upload(page: Page, pptx_path: Path, pdf_path: Path, txt_path: Path, custom_file: Path | None) -> str:
    targets = [custom_file] if custom_file else [pdf_path, pptx_path]
    summary_parts: list[str] = []

    for fpath in targets:
        assert fpath is not None and fpath.is_file(), f"Slide file missing: {fpath}"
        with page.expect_response(lambda r: "/slides/parse" in r.url, timeout=20000) as r_info:
            page.set_input_files("#slideFile", str(fpath))
        resp = r_info.value
        assert resp.status == 200, f"/slides/parse({fpath.name}) -> HTTP {resp.status}"
        body = resp.json()
        assert body["page_count"] >= 1, f"{fpath.name}: page_count={body['page_count']}"
        assert len(body["keywords"]) >= 1, f"{fpath.name}: 0 keywords extracted"

        page.wait_for_function("slideLoading === false && slidePages.length > 0", timeout=5000)
        status_txt = page.locator("#slideStatusBox").inner_text()
        assert fpath.name in status_txt, f"Filename {fpath.name} not shown in #slideStatusBox"
        assert str(body["page_count"]) in status_txt, "Page count missing in #slideStatusBox"
        assert page.locator("#btnClearSlide").is_visible(), "#btnClearSlide should be visible"
        summary_parts.append(f"{fpath.suffix}:{body['page_count']}p/{len(body['keywords'])}kw")

    # Negative test: invalid .txt upload must show friendly error without crashing
    with page.expect_response(
        lambda r: "/slides/parse" in r.url,
        timeout=10000,
    ) as bad_info:
        page.set_input_files("#slideFile", str(txt_path))
    assert bad_info.value.status == 400, f"Expected 400 for .txt, got {bad_info.value.status}"
    err_box = page.locator("#statusBox")
    assert err_box.is_visible(), "#statusBox not visible after invalid .txt slide upload"
    err_text = err_box.inner_text().strip()
    assert len(err_text) > 5 and "Traceback" not in err_text, f"Unfriendly error message: {err_text}"

    # Re-attach valid slide deck so downstream tests have slide state
    restore_file = custom_file if custom_file else pptx_path
    with page.expect_response(lambda r: "/slides/parse" in r.url, timeout=20000) as ok_info:
        page.set_input_files("#slideFile", str(restore_file))
    assert ok_info.value.status == 200
    page.wait_for_function("slideLoading === false && slidePages.length > 0", timeout=5000)

    return f"PASS ({', '.join(summary_parts)}, .txt->400 handled)"


def test_transcript_search(page: Page) -> str:
    has_segs = page.evaluate(
        "Boolean((aiData && aiData.segments && aiData.segments.length) || (asrData && asrData.segments && asrData.segments.length))"
    )
    if not has_segs:
        with page.expect_response(lambda r: "/demo-sample" in r.url, timeout=15000) as r_info:
            page.locator('button[onclick="loadDemo()"]').first.click()
        assert r_info.value.status == 200, f"/demo-sample HTTP {r_info.value.status}"

    total_segs = page.locator("#transcriptArea [data-seg-idx]").count()
    assert total_segs >= 2, f"Expected >=2 transcript segments before search, got {total_segs}"

    keyword = page.evaluate(
        """() => {
            const segs = (aiData && aiData.segments) ? aiData.segments : (asrData ? asrData.segments : []);
            const terms = (aiData && Array.isArray(aiData.terms)) ? aiData.terms.map(t => t.term_zh).filter(Boolean) : [];
            const candidates = [...terms, "Excel", "Power Query", "DAX", "工作表", "Power BI"];
            for (const kw of candidates) {
                const low = String(kw).toLowerCase();
                const hits = segs.filter(s => String(s.text_clean || s.text_raw || s.text || "").toLowerCase().includes(low));
                if (hits.length >= 1 && hits.length < segs.length) return kw;
            }
            return candidates[0] || "Power BI";
        }"""
    )

    page.fill("#transcriptSearchInput", keyword)
    filtered_segs = page.locator("#transcriptArea [data-seg-idx]").count()
    assert 1 <= filtered_segs < total_segs, f"Search '{keyword}' did not filter subset: {filtered_segs}/{total_segs}"

    count_badge = page.locator("#transcriptSearchCount")
    assert count_badge.is_visible(), "#transcriptSearchCount hidden during active search"
    assert count_badge.inner_text().strip() == f"{filtered_segs}/{total_segs}"

    marks = page.locator("#transcriptArea mark")
    mark_count = marks.count()
    assert mark_count >= 1, f"Expected <mark> highlight for '{keyword}', got 0"
    for idx in range(mark_count):
        assert marks.nth(idx).inner_text().strip().lower() == keyword.lower()

    clear_btn = page.locator("#btnClearTranscriptSearch")
    assert clear_btn.is_visible(), "#btnClearTranscriptSearch hidden during active search"
    clear_btn.click()

    assert page.locator("#transcriptSearchInput").input_value() == ""
    assert page.locator("#transcriptArea mark").count() == 0, "<mark> tags remained after clearing search"
    restored_segs = page.locator("#transcriptArea [data-seg-idx]").count()
    assert restored_segs == total_segs, f"Expected {total_segs} restored segments, got {restored_segs}"
    assert not count_badge.is_visible(), "#transcriptSearchCount still visible after clearing search"

    return f"PASS (kw='{keyword}', {filtered_segs}/{total_segs} segs, marks={mark_count}, restored={restored_segs})"


def test_enhance(page: Page, slide_path: Path, created_ids: list[int]) -> str:
    _ensure_demo_and_slides(page, slide_path)

    with page.expect_response(lambda r: "/enhance" in r.url, timeout=95000) as r_info:
        page.click("#btnEnhance")
    resp = r_info.value
    req_payload = json.loads(resp.request.post_data or "{}")
    assert req_payload.get("slide_keywords"), "/enhance request missing slide_keywords"
    assert req_payload.get("slide_pages"), "/enhance request missing slide_pages"
    assert req_payload.get("glossary_id") == "powerbi", f"/enhance unexpected glossary_id={req_payload.get('glossary_id')}"
    assert resp.status == 200, f"/enhance HTTP {resp.status}: {resp.text()[:160]}"

    data = resp.json()
    lec_id = data.get("lecture_id")
    if isinstance(lec_id, int) and lec_id not in created_ids:
        created_ids.append(lec_id)

    page.wait_for_function("Boolean(aiData && Array.isArray(aiData.segments) && aiData.segments.length)", timeout=5000)
    return f"PASS (lecture_id={lec_id}, terms={len(data.get('terms') or [])})"


def test_ask_citation(page: Page, slide_path: Path) -> str:
    _ensure_demo_and_slides(page, slide_path)
    page.click("#rTabQa")

    clear_qa_btn = page.locator("#btnClearQa")
    if not clear_qa_btn.is_disabled():
        clear_qa_btn.click()
    assert clear_qa_btn.is_disabled(), "#btnClearQa should be disabled when chat is empty"

    q = "課程開頭提到什麼？投影片中 DAX 函式 SUMX 計算的年度毛利率 KPI 是多少？請務必同時標註逐字稿時間 [MM:SS] 與投影片 [Slide 2]。"
    page.fill("#qaInput", q)
    with page.expect_response(lambda r: "/ask" in r.url, timeout=95000) as r_info:
        page.click("#btnAskSend")
    resp = r_info.value
    req_payload = json.loads(resp.request.post_data or "{}")
    assert req_payload.get("slide_pages"), "/ask request missing slide_pages"
    assert req_payload.get("history") == [], f"Turn 1 /ask expected empty history, got {req_payload.get('history')}"
    assert resp.status == 200, f"/ask HTTP {resp.status}: {resp.text()[:160]}"
    body = resp.json()
    assert body.get("slide_context_used") is True, "/ask did not activate slide RAG context"

    page.wait_for_function("qaHistory.length === 2 && !qaHistory.some(m => m.loading)", timeout=5000)
    ts_count = page.locator('#qaMessages button[onclick^="seekTo("]').count()
    slide_btns = page.locator('#qaMessages button[onclick^="openSlidePreview("]')
    slide_count = slide_btns.count()
    assert ts_count >= 1, f"Missing [MM:SS] badge in Q&A answer: {body.get('answer', '')[:140]}"
    assert slide_count >= 1, f"Missing [Slide N] badge in Q&A answer: {body.get('answer', '')[:140]}"

    first_slide_btn = slide_btns.first
    first_slide_btn.hover()
    first_slide_btn.click()
    preview_box = page.locator("#slidePreviewBox")
    assert preview_box.is_visible(), "#slidePreviewBox did not appear on [Slide N] click"
    preview_text = page.locator("#slidePreviewBody").inner_text().strip()
    assert len(preview_text) > 5, "Slide preview content is empty"

    suggested = body.get("suggested_questions")
    assert isinstance(suggested, list) and len(suggested) >= 1, f"Turn 1 /ask missing suggested_questions: {suggested}"
    chip_btns = page.locator('#qaMessages button[onclick="askSuggestedQuestion(this)"]')
    assert chip_btns.count() == len(suggested) and chip_btns.first.is_visible(), "Suggested question chips not rendered"
    followup_q = (chip_btns.first.get_attribute("data-question") or "").strip()
    assert len(followup_q) > 2, "Suggested question chip has empty data-question"

    # Turn 2: click suggested follow-up chip and verify multi-turn history payload
    with page.expect_response(lambda r: "/ask" in r.url, timeout=95000) as r2_info:
        chip_btns.first.click()
    resp2 = r2_info.value
    req2_payload = json.loads(resp2.request.post_data or "{}")
    assert req2_payload.get("question") == followup_q, "Turn 2 question mismatch with clicked chip"
    hist = req2_payload.get("history")
    assert isinstance(hist, list) and len(hist) == 2, f"Turn 2 /ask missing turn-1 history: {hist}"
    assert hist[0].get("role") == "user" and hist[0].get("content") == q
    assert hist[1].get("role") == "assistant" and hist[1].get("content") == body.get("answer")
    assert resp2.status == 200, f"Turn 2 /ask HTTP {resp2.status}: {resp2.text()[:160]}"
    body2 = resp2.json()
    assert len((body2.get("answer") or "").strip()) > 5, "Turn 2 /ask returned empty answer"

    page.wait_for_function("qaHistory.length === 4 && !qaHistory.some(m => m.loading)", timeout=5000)

    # Copy button check
    copy_btns = page.locator('#qaMessages button[onclick^="copyQaAnswer("]')
    assert copy_btns.count() == 2, f"Expected 2 copy buttons after 2 turns, got {copy_btns.count()}"
    copy_btns.last.click()
    page.wait_for_function("copiedMsgIdx === 3", timeout=3000)
    assert "✓" in copy_btns.last.inner_text(), "Copy button did not enter copied state"
    clip_text = page.evaluate("navigator.clipboard.readText()")
    assert clip_text == body2.get("answer"), "Clipboard content mismatch after clicking Copy"

    # Clear conversation button (#btnClearQa) check
    assert clear_qa_btn.is_visible() and not clear_qa_btn.is_disabled(), "#btnClearQa should be enabled"
    clear_qa_btn.click()
    assert page.evaluate("qaHistory.length") == 0, "qaHistory not cleared after #btnClearQa click"
    assert clear_qa_btn.is_disabled(), "#btnClearQa should become disabled after clearing chat"
    assert page.locator('#qaMessages button[onclick^="copyQaAnswer("]').count() == 0

    return f"PASS (2 turns, chips={len(suggested)}, ts={ts_count}, slide={slide_count}, copy+clear ok)"


def test_summarize_history(page: Page, base_url: str, slide_path: Path, created_ids: list[int]) -> str:
    # Ensure a saved lecture with slides exists in SQLite
    lec_id = page.evaluate("currentLectureId")
    if not lec_id:
        test_enhance(page, slide_path, created_ids)
        lec_id = page.evaluate("currentLectureId")
    assert isinstance(lec_id, int) and lec_id > 0, f"Invalid currentLectureId={lec_id}"

    # 1. Run /summarize
    btn_sum = page.locator("#btnSummarize")
    btn_sum.wait_for(state="visible", timeout=10000)
    page.wait_for_function("!document.getElementById('btnSummarize').disabled", timeout=10000)
    with page.expect_response(lambda r: "/summarize" in r.url, timeout=120000) as sum_info:
        btn_sum.click()
    assert sum_info.value.status == 200, f"/summarize HTTP {sum_info.value.status}"
    assert page.locator("#summaryCard").is_visible(), "#summaryCard hidden after /summarize"
    sum_disc = page.locator('#summaryCard [data-i18n="ai.disclaimer"]')
    assert sum_disc.is_visible() and len(sum_disc.inner_text().strip()) > 10, "Summary ai.disclaimer hidden or empty"

    # 1b. Interactive 3D Flashcards (flip, next/prev, mastered)
    flip_card = page.locator("#activeFlipCard")
    if flip_card.count() > 0:
        assert flip_card.is_visible(), "#activeFlipCard hidden in flip mode"
        flip_card.click()
        assert page.evaluate("document.getElementById('activeFlipCard').classList.contains('is-flipped')"), (
            "Flashcard did not flip on click"
        )
        total_cards = page.evaluate("(summaryData && summaryData.flashcards) ? summaryData.flashcards.length : 0")
        if total_cards >= 2:
            page.locator('#summaryCard button[onclick="nextFlashcard()"]').click()
            assert page.evaluate("flashcardIdx === 1 && !flashcardFlipped"), "nextFlashcard() did not advance"
            page.locator('#summaryCard button[onclick="prevFlashcard()"]').click()
            assert page.evaluate("flashcardIdx === 0"), "prevFlashcard() did not return to 0"
        page.locator('#summaryCard button[onclick^="toggleFlashcardMastered("]').first.click()
        assert page.evaluate("Boolean(masteredCards[0])"), "toggleFlashcardMastered(0) did not mark mastered"

    # 1c. Focus Mode (#btnToggleSidebar collapse & expand)
    toggle_sb = page.locator("#btnToggleSidebar")
    assert toggle_sb.is_visible(), "#btnToggleSidebar not visible"
    toggle_sb.click()
    assert not page.locator("#leftSidebar").is_visible(), "#leftSidebar still visible in Focus Mode"
    assert page.evaluate("document.getElementById('centerColumn').classList.contains('lg:col-span-8')"), (
        "#centerColumn did not expand to lg:col-span-8"
    )
    toggle_sb.click()
    assert page.locator("#leftSidebar").is_visible(), "#leftSidebar did not reopen after second toggle"
    assert page.evaluate("document.getElementById('centerColumn').classList.contains('lg:col-span-5')"), (
        "#centerColumn did not restore to lg:col-span-5"
    )

    # 2. Reload page (F5) and reopen saved lecture from SQLite history drawer
    page.reload(wait_until="domcontentloaded")
    page.wait_for_function("Array.isArray(slidePages) && slidePages.length === 0", timeout=5000)

    with page.expect_response(lambda r: r.url.endswith("/lectures"), timeout=15000) as list_info:
        page.click('button[onclick="openDrawer(\'lectures\')"]')
    assert list_info.value.status == 200
    lectures = list_info.value.json().get("lectures") or []
    matching = next((item for item in lectures if item.get("id") == lec_id), None)
    assert matching is not None, f"Lecture #{lec_id} missing in GET /lectures"
    assert matching.get("has_slides") is True, f"Lecture #{lec_id} has_slides != True"

    load_btn = page.locator(f'#drawerLecturesBody button[onclick="loadSavedLecture({lec_id})"]')
    assert load_btn.is_visible(), f"Load button for lecture #{lec_id} not visible in drawer"
    with page.expect_response(lambda r: f"/lectures/{lec_id}" in r.url, timeout=15000) as det_info:
        load_btn.click()
    assert det_info.value.status == 200

    page.wait_for_function("Array.isArray(slidePages) && slidePages.length > 0", timeout=5000)
    restored_pages = page.evaluate("slidePages.length")
    restored_kws = page.evaluate("slideKeywords.length")
    assert restored_pages >= 1 and restored_kws >= 1, "Failed to restore slide_pages/slide_keywords"
    assert page.locator("#btnClearSlide").is_visible(), "#btnClearSlide hidden after history restore"

    # 3. Delete test lecture via History drawer delete button + Custom Confirm Modal (#confirmModal) + Toast
    with page.expect_response(lambda r: r.url.endswith("/lectures"), timeout=15000) as list2_info:
        page.click('button[onclick="openDrawer(\'lectures\')"]')
    assert list2_info.value.status == 200

    del_btn = page.locator(f'#drawerLecturesBody button[onclick="deleteSavedLecture({lec_id})"]')
    assert del_btn.is_visible(), f"Delete button for lecture #{lec_id} not visible in drawer"
    del_btn.click()

    confirm_modal = page.locator("#confirmModal")
    assert confirm_modal.is_visible(), "#confirmModal did not open on deleteSavedLecture"
    with page.expect_response(
        lambda r: r.request.method == "DELETE" and r.url.endswith(f"/lectures/{lec_id}"),
        timeout=15000,
    ) as del_info:
        with page.expect_response(
            lambda r: r.request.method == "GET" and r.url.endswith("/lectures"),
            timeout=15000,
        ) as refresh_info:
            page.locator("#confirmModalOk").click()
    assert del_info.value.status == 200, f"DELETE /lectures/{lec_id} returned HTTP {del_info.value.status}"
    assert refresh_info.value.status == 200, f"GET /lectures refresh returned HTTP {refresh_info.value.status}"
    assert not confirm_modal.is_visible(), "#confirmModal stayed open after confirming"
    page.wait_for_function(
        f"!document.querySelector('#drawerLecturesBody button[onclick=\"loadSavedLecture({lec_id})\"]')",
        timeout=5000,
    )
    assert page.locator("#toastContainer .toast-item").count() >= 1, "Toast notification did not appear after delete"
    page.click('button[onclick="closeDrawer()"]')
    if lec_id in created_ids:
        created_ids.remove(lec_id)

    return f"PASS (id={lec_id} 3D-cards+focus+modal+toast ok, restored {restored_pages}p/{restored_kws}kw & UI-deleted)"


def test_text_mode_md(page: Page, base_url: str, created_ids: list[int]) -> str:
    # Switch to Paste Text (0% GPU) tab
    page.click("#inputTabText")
    assert page.locator("#textInputPanel").is_visible(), "#textInputPanel hidden after tab switch"
    assert not page.locator("#audioInputPanel").is_visible(), "#audioInputPanel still visible in text mode"

    sample_text = "今天我們介紹 Power BI 的直條圖設計。匯入 Excel 前要先檢查合併儲存格。"
    page.fill("#pasteTextInput", sample_text)
    with page.expect_response(lambda r: "/enhance" in r.url, timeout=95000) as r_info:
        page.click("#btnRunTextEnhance")
    resp = r_info.value
    assert resp.status == 200, f"Text-mode /enhance HTTP {resp.status}: {resp.text()[:160]}"
    data = resp.json()
    lec_id = data.get("lecture_id")
    if isinstance(lec_id, int) and lec_id not in created_ids:
        created_ids.append(lec_id)

    segs = data.get("segments") or []
    assert len(segs) >= 2, f"Expected >=2 split segments, got {len(segs)}"
    assert all(s.get("start") is None and s.get("end") is None for s in segs), (
        f"Fabricated timestamps detected in text-only mode: {segs}"
    )

    page.wait_for_function("Boolean(aiData && aiData.segments && aiData.segments.length >= 2)", timeout=5000)
    assert page.locator('#transcriptArea button[onclick^="seekTo("]').count() == 0, (
        "Seek button with fabricated timestamp rendered in text-only mode"
    )
    assert "#1" in page.locator("#transcriptArea").inner_text(), "Missing #1 segment badge in text-only mode"

    # Test Markdown Study Notebook export (.md)
    with page.expect_download(timeout=10000) as dl_info:
        page.click('button[onclick="downloadMarkdown()"]')
    dl = dl_info.value
    assert dl.suggested_filename.endswith(".md"), f"Unexpected MD filename: {dl.suggested_filename}"
    dl_path = TMP_DIR / dl.suggested_filename
    dl.save_as(str(dl_path))
    md_text = dl_path.read_text(encoding="utf-8")
    assert md_text.lstrip("\ufeff").startswith("# ") and "## " in md_text, "Exported Markdown missing headings"
    assert "Power BI" in md_text, "Exported Markdown missing normalized transcript content"

    # Switch back to Audio tab and delete temporary lecture
    page.click("#inputTabAudio")
    assert page.locator("#audioInputPanel").is_visible(), "#audioInputPanel did not restore"
    if isinstance(lec_id, int):
        del_st = _delete_lecture_http(base_url, lec_id)
        assert del_st == 200, f"Cleanup DELETE /lectures/{lec_id} HTTP {del_st}"
        if lec_id in created_ids:
            created_ids.remove(lec_id)

    return f"PASS (0%-GPU {len(segs)} segs start=null, md={len(md_text)}B)"


def main() -> int:
    parser = argparse.ArgumentParser(description="StudyMate headless Playwright E2E smoke runner")
    parser.add_argument("--only", default="all", help="Comma-separated cases or 'all'")
    parser.add_argument("--file", default="", help="Optional custom .pdf/.pptx slide path")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target StudyMate URL")
    parser.add_argument("--keep-tmp", action="store_true", help="Do not delete tmp_e2e/ on exit")
    args = parser.parse_args()

    selected = (
        list(ALL_CASES)
        if args.only.strip().lower() == "all"
        else [c.strip() for c in args.only.split(",") if c.strip()]
    )
    unknown = [c for c in selected if c not in ALL_CASES]
    if unknown:
        print(json.dumps({"status": "FAIL", "error": f"Unknown --only case(s): {unknown}", "valid": ALL_CASES}))
        return 2

    try:
        _check_server_alive(args.base_url)
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False))
        return 1

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    pptx_path = _create_sample_pptx(TMP_DIR / "sample_slides.pptx")
    pdf_path = _create_sample_pdf(TMP_DIR / "sample_slides.pdf")
    txt_path = TMP_DIR / "invalid_notes.txt"
    txt_path.write_text("Not a valid PDF or PPTX slide file.", encoding="utf-8")
    custom_file = Path(args.file).resolve() if args.file.strip() else None
    active_slide = custom_file if custom_file else pptx_path

    results: dict[str, str] = {}
    console_errors: list[str] = []
    net_errors: list[str] = []
    created_lecture_ids: list[int] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                permissions=["clipboard-read", "clipboard-write"],
            )
            page = context.new_page()

            page.on("pageerror", lambda err: console_errors.append(f"pageerror: {err}"))

            def _on_console(msg: Any) -> None:
                if msg.type != "error":
                    return
                txt = msg.text
                # Ignore expected HTTP 400 console message from negative .txt upload check
                if "status of 400" in txt:
                    return
                console_errors.append(f"console.error: {txt}")

            def _on_response(resp: Any) -> None:
                if resp.status >= 500 or resp.status == 422:
                    net_errors.append(f"HTTP {resp.status}: {resp.request.method} {resp.url}")
                elif resp.status == 404 and "favicon" in resp.url.lower():
                    net_errors.append(f"HTTP 404: {resp.request.method} {resp.url}")

            page.on("console", _on_console)
            page.on("response", _on_response)

            with page.expect_response(lambda r: r.url.endswith("/glossaries"), timeout=15000) as gl_info:
                page.goto(args.base_url, wait_until="domcontentloaded", timeout=20000)
            assert gl_info.value.status == 200, f"GET /glossaries HTTP {gl_info.value.status}"
            glossaries_body = gl_info.value.json()

            for case in selected:
                if case == "console_net":
                    continue
                try:
                    if case == "responsive_mascots":
                        results[case] = test_responsive_mascots(page)
                    elif case == "i18n":
                        results[case] = test_i18n(page, glossaries_body)
                    elif case == "slide_upload":
                        results[case] = test_slide_upload(page, pptx_path, pdf_path, txt_path, custom_file)
                    elif case == "transcript_search":
                        results[case] = test_transcript_search(page)
                    elif case == "enhance":
                        results[case] = test_enhance(page, active_slide, created_lecture_ids)
                    elif case == "ask_citation":
                        results[case] = test_ask_citation(page, active_slide)
                    elif case == "summarize_history":
                        results[case] = test_summarize_history(page, args.base_url, active_slide, created_lecture_ids)
                    elif case == "text_mode_md":
                        results[case] = test_text_mode_md(page, args.base_url, created_lecture_ids)
                except Exception as exc:
                    results[case] = f"FAIL: {exc}"

            if "console_net" in selected:
                issues = console_errors + net_errors
                results["console_net"] = "PASS (0 errors)" if not issues else f"FAIL: {issues[:5]}"

            browser.close()
    finally:
        for lid in list(created_lecture_ids):
            _delete_lecture_http(args.base_url, lid)
        if not args.keep_tmp:
            shutil.rmtree(TMP_DIR, ignore_errors=True)

    failed = {k: v for k, v in results.items() if v.startswith("FAIL")}
    overall = "PASS" if not failed and not console_errors and not net_errors else "FAIL"
    summary = {
        "status": overall,
        "results": results,
        "console_errors": console_errors[:5],
        "http_500_422": net_errors[:5],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
