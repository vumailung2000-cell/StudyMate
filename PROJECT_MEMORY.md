# PROJECT_MEMORY.md — Bộ nhớ ngữ cảnh dự án StudyMate

## 1. Thông tin cốt lõi luận văn
- **Đề tài:** 「以 Web App 為基礎之國際學生中文專業課程學習輔助系統建置與評估」
- **Phần cứng:** Windows, Intel Core i5-9300H, GPU NVIDIA GTX 1650 (4GB VRAM).
- **GitHub:** `https://github.com/vumailung2000-cell/StudyMate` (nhánh `main` & `dev` đã đồng bộ, dùng `.gitattributes` nhận diện ~98% Python).

## 2. Kiến trúc kỹ thuật đang chạy ổn định (KHÔNG tự ý phá vỡ)
- **Local ASR (`app/asr_engine.py`):** `Breeze-ASR-25` CTranslate2 (`device="cuda"`, `compute_type="int8"`, `vad_filter=True`, `OpenCC("s2tw")`).
- **LLM Hậu kỳ & AI Study (`app/llm_postprocess.py`):** Gemini API (ưu tiên `gemini-3.7-flash` + fallback `gemini-3.8-flash` / `2.5-flash` / `3.5-flash-lite`) kết hợp từ điển `data/glossary_powerbi.json` thực hiện hậu kỳ 3 lớp, hỏi đáp có trích dẫn `[MM:SS]` (`/ask`) và tóm tắt + flashcard (`/summarize`).
- **Cơ sở dữ liệu (`app/database.py`):** SQLite `data/studymate.db` gồm 2 bảng `lectures` và `glossary`.
- **Backend, UI & Truy cập từ xa:** FastAPI (`app/main.py` + `app/static/index.html` Dark Emerald 3 ngôn ngữ `vi/en/zh-TW`), chạy P2P cố định qua `start_tailscale.ps1`.
- **Đánh giá & Kiểm thử:** `scripts/evaluate_cer.py` xuất báo cáo ra `benchmark_out/thesis_layer1_vs_layer2_eval.md` & `.csv`; bộ kiểm thử `tests/` đạt `30 / 30 PASS`.

## 3. Tiến độ hiện tại & Việc tiếp theo
- [x] Khảo sát & benchmark ASR (Breeze ASR 25 INT8 vượt trội Qwen3-ASR-0.6B)
- [x] Xây dựng FastAPI + Pipeline hậu kỳ 3 lớp + Giao diện Dark Emerald 3 ngôn ngữ
- [x] Hoàn thành Giai đoạn 2: SQLite (`lectures`, `glossary`), `/ask`, `/summarize`, Tailscale P2P, 28/28 unit tests PASS
- [x] Bổ sung chỉ số **KER (Keyword Error Rate)** và **RERR** chuẩn Zhang et al. (IEEE Access 2026) vào `scripts/evaluate_cer.py`
- [x] Tích hợp nạp Slide bài giảng (`.pdf` / `.pptx`) cho RAG và từ điển động (hoàn thành đủ 3 bước: `app/slide_parser.py`, `POST /slides/parse`, SQLite `slide_pages_json`/`slide_keywords_json`, nối vào `/enhance` & `/ask`, UI nạp Slide + trích dẫn `[Slide N]` xem nhanh 3 ngôn ngữ trong `app/static/index.html`, `38 / 38` unit tests PASS)
- [x] Thiết lập skill `.agent/skills/test_web/SKILL.md`, cài Playwright Chromium vào `.venv`, bổ sung `DELETE /lectures/{id}`, tối ưu Gemini HTTP timeout (`25s`) + cooldown auto-fallback `503/429` trong `app/llm_postprocess.py`, và xác nhận `scripts/e2e_smoke.py --only summarize_history,console_net` đạt `PASS` (`0` lỗi console/HTTP)
- [x] Xây dựng công cụ tự động sinh ngữ liệu đa môn học cold-start (LLM + `edge-tts`): `data/glossary_database.json` (20 thuật ngữ 資料庫系統), `scripts/generate_domain_corpus.py`, `tests/test_domain_corpus.py` (`42 / 42` unit tests PASS)
- [x] Hoàn tất đánh giá định lượng đa môn học (Cơ sở dữ liệu): hỗ trợ `glossary_path` tùy chỉnh trong `app/llm_postprocess.py`, tạo `scripts/run_domain_eval.py`, chạy thực nghiệm trên `benchmark_out/corpus_database/synthetic_lecture.wav` xuất `benchmark_out/thesis_database_eval.md` & `.csv` — Layer 1 → Layer 2: CER `2.33% → 0.00%` (RERR `+100.00%`), KER `45.00% → 5.00%` (RERR `+88.89%`), Punctuation F1 `0.00% → 98.73%`, Domain Term Accuracy `60.00% → 100.00%`; `42 / 42` unit tests PASS
- [x] Tối ưu sâu Backend AI (`app/llm_postprocess.py`, `app/main.py`): failover tức thì sang `gemini-2.5-flash` (< 1s, cooldown `300s` cho `429` / `120s` cho `503`), bộ phân tích JSON an toàn `_parse_gemini_json()`, nâng cấp `POST /ask` hỗ trợ `history` (tối đa 6 lượt), kết hợp 3 nguồn ngữ cảnh (Transcript + Slide RAG mở rộng liên ngôn ngữ + Thuật ngữ), siết chống bịa đặt 3 ngôn ngữ & trả `suggested_questions`; bổ sung `GET /glossaries` và `glossary_id` trong `POST /enhance` (`47 / 47` unit tests PASS)
- [x] Nâng cấp toàn diện giao diện `app/static/index.html` (Dark Emerald 3 cột, đồng bộ `107` khóa `UI_I18N` 3 ngôn ngữ `vi/en/zh-TW`): bộ chọn từ điển động `<select id="glossarySelect">` gọi `GET /glossaries` nối `POST /enhance`; tab Hỏi đáp AI hỗ trợ hội thoại nối tiếp `qaHistory` (tối đa 6 lượt), nút "Xóa hội thoại", chip `suggested_questions`, `Enter` / `Shift+Enter`, bong bóng suy nghĩ, định dạng markdown/mã/công thức + nút Sao chép; cột giữa tự động highlight phụ đề theo `timeupdate` và lọc nhanh từ khóa liên ngôn ngữ (`47 / 47` unit tests PASS)
- [x] Mở rộng & nghiệm thu toàn diện E2E trình duyệt thật (`scripts/e2e_smoke.py`, `7 / 7` ca `PASS`, `console_errors: []`, `http_500_422: []`): xác nhận `<select id="glossarySelect">` nạp đủ `powerbi` / `database` / `auto` từ `GET /glossaries` và đổi nhãn chuẩn `vi/en/zh-TW`; ô tìm kiếm `#transcriptSearchInput` lọc đúng `5/25` đoạn khớp kèm thẻ `<mark>` và khôi phục `25/25` đoạn khi xóa lọc; hội thoại `/ask` nối tiếp 2 lượt qua chip `suggested_questions` (kèm mảng `history` lượt 1), trích dẫn `[MM:SS]` + `[Slide N]`, nút Sao chép và nút Xóa hội thoại (`#btnClearQa`)
- [x] Tinh chỉnh hoàn thiện đợt cuối & xuất bộ tài liệu GitHub song ngữ: bổ sung failover tức thì `504`/`DEADLINE_EXCEEDED` (cooldown `120s`) và thứ tự dự phòng ổn định (`gemini-2.5-flash` → `3.5-flash-lite` → `3.6-flash` → `3.7-flash`) trong `app/llm_postprocess.py`; bổ sung favicon, nút xóa lịch sử bài giảng `DELETE /lectures/{id}` có `confirm()` 3 ngôn ngữ (`109` khóa `UI_I18N`, `node --check` PASS) và bộ đếm `(Xs)` cho `/transcribe` & `/enhance` trong `app/static/index.html`; xuất bộ README song ngữ 1 chạm `README.md` (繁體中文) & `README.vi.md` (Tiếng Việt) (`47 / 47` unit tests PASS)
- [ ] Mở rộng bộ dữ liệu chuyên ngành & thu thập khảo sát người dùng (SUS)

## 4. Quy tắc bắt buộc cho AI Agent
1. Tuyệt đối KHÔNG đọc hoặc hiển thị `.env` hay `data/studymate.db`.
2. KHÔNG tự ý đọc các tệp JSON/TXT lớn trong `benchmark_out/` hoặc `results/` trừ khi được chỉ định rõ.
3. Cuối mỗi phiên làm việc, cập nhật lại mục "3. Tiến độ hiện tại" trong `PROJECT_MEMORY.md`.