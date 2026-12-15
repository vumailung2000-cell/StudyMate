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
- [ ] Mở rộng bộ dữ liệu chuyên ngành & thu thập khảo sát người dùng (SUS)

## 4. Quy tắc bắt buộc cho AI Agent
1. Tuyệt đối KHÔNG đọc hoặc hiển thị `.env` hay `data/studymate.db`.
2. KHÔNG tự ý đọc các tệp JSON/TXT lớn trong `benchmark_out/` hoặc `results/` trừ khi được chỉ định rõ.
3. Cuối mỗi phiên làm việc, cập nhật lại mục "3. Tiến độ hiện tại" trong `PROJECT_MEMORY.md`.