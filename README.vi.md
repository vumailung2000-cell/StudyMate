[🇹🇼 繁體中文](README.md) | [🇻🇳 Tiếng Việt](README.vi.md)

# StudyMate — 中文專業課程學習輔助系統

**Đề tài Luận văn Thạc sĩ:** 以 Web App 為基礎之國際學生中文專業課程學習輔助系統建置與評估  
*(Xây dựng và đánh giá hệ thống Web App hỗ trợ học tập các môn chuyên ngành bằng tiếng Trung cho sinh viên quốc tế tại Đài Loan)*

---

## 1. Kiến trúc hệ thống (Kiến trúc lai 3 lớp / 3-Layer Hybrid Architecture)

1. **Local ASR (Offline trên NVIDIA GTX 1650 4GB VRAM):**
   - Mô hình: `Breeze-ASR-25` (`CTranslate2 INT8` + `Silero VAD` + `Hotwords` + `OpenCC("s2tw")`, cấu hình tại `app/config.py`).
   - Backend: `FastAPI` (`app/main.py`) nạp model một lần trong `lifespan`, khóa luồng GPU bằng `asr_lock`, chuẩn hóa âm thanh/video qua `FFmpeg` (16 kHz mono WAV).
2. **Hậu xử lý LLM có kiểm soát (`app/llm_postprocess.py` + Từ điển chuyên ngành động):**
   - Tích hợp Gemini API với cơ chế tự động failover tức thì theo chuỗi model ổn định (`gemini-2.5-flash` → `gemini-3.5-flash-lite` → `gemini-3.6-flash` → `gemini-3.7-flash`; cooldown `300s` cho `429`, cooldown `120s` cho `503`/`504`/`DEADLINE_EXCEEDED`) và bộ phân tích JSON chống lỗi cú pháp.
   - **Layer 1 (Raw ASR):** Bảo toàn nguyên vẹn văn bản nhận diện gốc và mốc thời gian.
   - **Layer 2 (Controlled Proofreading):** Bổ sung dấu câu Phồn thể Đài Loan, sửa lỗi đồng âm/code-switching có kiểm chứng đối chiếu (`validate_correction`), chuẩn hóa bí danh thuật ngữ mà không viết lại ý giảng viên.
   - **Layer 3 (Contextual Terminology):** Trích xuất thuật ngữ chuyên ngành đã đối chiếu thực tế trên câu (`add_extracted_term`), kèm Pinyin, tiếng Anh, nghĩa tiếng Việt và giải thích theo ngữ cảnh bài giảng.
3. **Tính năng Web App đã hoàn thiện (`/ui` — `app/static/index.html`, giao diện Dark Emerald 3 cột, hỗ trợ 3 ngôn ngữ `vi / en / zh-TW`):**
   - **Đa ngôn ngữ toàn diện:** Đồng bộ `109` khóa giao diện (`UI_I18N`) cho **Tiếng Việt (`vi`)**, **English (`en`)** và **繁體中文 (`zh-TW`)**.
   - **Bộ chọn từ điển chuyên ngành động (`GET /glossaries`):** Tự động nạp danh sách từ điển môn học (`powerbi`, `database`, `auto`) và nối trực tiếp `glossary_id` vào `POST /enhance`.
   - **Nạp Slide bài giảng & Slide RAG (`POST /slides/parse`):** Hỗ trợ tệp `.pdf` và `.pptx` (`app/slide_parser.py`), tự trích xuất nội dung từng trang cùng từ khóa chuyên ngành để cung cấp ngữ cảnh cho `/enhance` và `/ask`, lưu trữ bền vững trong SQLite (`slide_pages_json`, `slide_keywords_json`) và cho phép xem nhanh nội dung từng trang Slide ngay trên giao diện.
   - **Hỏi đáp AI đa lượt theo ngữ cảnh (`POST /ask`):** Hỗ trợ lịch sử hội thoại nối tiếp (`history` tối đa 6 lượt), kết hợp 3 nguồn ngữ cảnh (Transcript + Slide RAG liên ngôn ngữ + Thuật ngữ), siết chống bịa đặt 3 ngôn ngữ, đính kèm trích dẫn bấm được `[MM:SS]` + `[Slide N]`, chip câu hỏi gợi ý (`suggested_questions`), định dạng markdown/mã/công thức, nút **Sao chép** và nút **Xóa hội thoại**.
   - **Phụ đề tương tác & Tóm tắt ôn tập:** Trình phát audio dạng sóng tự động tô sáng đoạn phụ đề đang phát theo `timeupdate`, thanh tìm kiếm nhanh từ khóa liên ngôn ngữ kèm tô sáng `<mark>`, chuyển đổi Layer 1–2, khung **Tóm tắt cấu trúc & Thẻ ôn tập (Flashcards)** (`POST /summarize`), cùng bộ đếm giây trực quan `(Xs)` khi chạy ASR hoặc chuẩn hóa AI.
   - **Lưu trữ & Xuất dữ liệu (`app/database.py`):** SQLite cục bộ (`data/studymate.db`) lưu lịch sử bài giảng (hỗ trợ mở lại và xóa có xác nhận `DELETE /lectures/{id}`) và sổ tay thuật ngữ tích lũy (`GET /glossary`, xuất `CSV`), xuất học liệu `TXT`, `SRT` (Layer 1 & Layer 2), `JSON`; hỗ trợ truy cập từ xa P2P ổn định qua Tailscale (`start_tailscale.ps1`).
4. **Đánh giá định lượng & Ngữ liệu đa môn học:**
   - `scripts/evaluate_cer.py`: Đánh giá định lượng Lớp 1 vs. Lớp 2 với các chỉ số **CER**, **KER (Keyword Error Rate)**, **RERR** (chuẩn Zhang et al., *IEEE Access*, 2026), **Punctuation Recall / F1** và **Domain Term Accuracy**.
   - `scripts/generate_domain_corpus.py` & `scripts/run_domain_eval.py`: Tự động sinh ngữ liệu bài giảng đa môn học cold-start (LLM + `edge-tts`) và chạy quy trình đánh giá định lượng đầu-cuối cho môn học mới.
   - `scripts/verify_transcripts.py`: Đối chiếu 3 nguồn (`NotebookLM`, `Breeze ASR`, `Paraformer`), xuất báo cáo HTML cục bộ 3 ngôn ngữ (`vi / en / zh-TW`).

---

## 2. Kết quả thực nghiệm định lượng

### 2.1. So sánh cấu hình `beam_size` trên Breeze ASR 25 (Bài giảng Power BI 890.81s / ~14p51s, GTX 1650 4GB)
*(Nguồn dữ liệu: `benchmark_out/beam_study_20261215/`, INT8, VAD=True, OpenCC=`s2t`)*

| Cấu hình | Nạp model | Thời gian nhận diện | Tốc độ | RTF | Peak VRAM | CER (`s2t`) | CER (`s2twp` đồng bộ từ vựng) | Term Recall | English Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breeze INT8 (`beam=1`)** | 2.58s | **143.32s** | **6.22x** | **0.1609** | **2,307 MB** | **1.57%** | **1.57%** | **100.00%** | 83.33% |
| **Breeze INT8 (`beam=3`)** | 2.42s | 196.48s | 4.53x | 0.2206 | 2,339 MB | 1.71% | 1.71% | **100.00%** | 83.33% |
| **Breeze INT8 (`beam=5`)** | 2.43s | 220.68s | 4.04x | 0.2477 | 2,403 MB | 1.73% | 1.73% | **100.00%** | 83.33% |

### 2.2. So sánh toàn hệ thống với các mô hình đối chiếu (Chuẩn hóa đồng bộ Phồn thể Đài Loan)

| Hệ thống / Mô hình | Thời gian chạy | Tốc độ | RTF | Peak VRAM | CER (%) | S / D / I | Term Recall | English Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StudyMate (Breeze INT8 + Gemini 3-Layer)** | ASR + 4 lô LLM | — | — | — | **0.97%** | **23 / 14 / 5** | **100.00%** | **100.00%** |
| **Breeze-ASR-25 INT8 (`beam=1`)** | 143.32s | 6.22x | 0.1609 | 2,307 MB | 1.57% | 38 / 11 / 19 | 96.15%–100% | 83.33% |
| **Qwen3-ASR-0.6B (FP16)** | 359.23s | 2.48x | 0.4033 | 2,247 MB | 3.34% | 97 / 40 / 8 | 96.15% | 100.00% |
| **FunASR Paraformer** | — | — | — | — | 4.22% | 121 / 49 / 13 | 84.62% | 91.67% |
| **SenseVoiceSmall** | — | — | — | — | 5.18% | 130 / 71 / 24 | 92.31% | 83.33% |

### 2.3. Đánh giá đối chứng hậu xử lý Lớp 1 → Lớp 2 trên 2 lĩnh vực chuyên ngành
*(Chuẩn hóa đối chiếu OpenCC `s2twp`; chỉ số KER & RERR theo phương pháp giải quyết bài toán cold-start của Zhang et al., IEEE Access, 2026)*

| Lĩnh vực & Nguồn ngữ liệu | Phiên bản | CER (%) | RERR (CER) | KER (%) | RERR (KER) | Punctuation F1 (%) | Domain Term Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Power BI (商業智慧)**<br>Âm thanh lớp học thực tế (`4,340` ký tự, `351` dấu câu, `94` lượt thuật ngữ)<br>*Nguồn:* `benchmark_out/thesis_layer1_vs_layer2_eval.md` | Layer 1 (Raw ASR)<br>**Layer 2 (Gemini + Glossary)** | 1.68%<br>**0.97%** | **+42.26%**<br>(`-0.71%`) | 5.32%<br>**3.19%** | **+40.04%**<br>(`-2.13%`) | 0.00%<br>**80.56%** | 88.46% (`23/26`)<br>**96.15% (`25/26`)** |
| **Hệ quản trị CSDL (資料庫系統)**<br>Ngữ liệu sinh tự động LLM + Edge-TTS (`601` ký tự, `39` dấu câu, `20` lượt thuật ngữ)<br>*Nguồn:* `benchmark_out/thesis_database_eval.md` | Layer 1 (Raw ASR)<br>**Layer 2 (Gemini + Glossary)** | 2.33%<br>**0.00%** | **+100.00%**<br>(`-2.33%`) | 45.00%<br>**5.00%** | **+88.89%**<br>(`-40.00%`) | 0.00%<br>**98.73%** | 60.00% (`12/20`)<br>**100.00% (`20/20`)** |

---

## 3. Kiểm thử & Chất lượng (Quality Assurance)

| Hạng mục kiểm thử | Công cụ / Phạm vi | Trạng thái |
| :--- | :--- | :---: |
| **Unit & Integration Tests** (`tests/`) | ASR/LLM post-processing & failover, Slide parser, SQLite CRUD, Glossary API, Multi-turn Q&A, Domain corpus | **47 / 47 PASS** |
| **Playwright E2E trên trình duyệt thật** (`scripts/e2e_smoke.py`) | `i18n` (3 ngôn ngữ + `#glossarySelect`), `slide_upload` (`.pdf`/`.pptx`/`.txt`), `transcript_search` (`<mark>`), `enhance`, `ask_citation` (2 lượt + chip gợi ý + Sao chép + Xóa hội thoại), `summarize_history`, `console_net` | **7 / 7 PASS**<br>(`0` console / HTTP `500`/`422`) |

---

## 4. Hướng dẫn cài đặt & khởi chạy nhanh (PowerShell)

```powershell
# 0. Cấu hình môi trường: tạo .env từ .env.example và điền GEMINI_API_KEY
Copy-Item .env.example .env

# 1. Khởi động Web App StudyMate
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# Mở giao diện học tập tại: http://127.0.0.1:8000/ui
# Kiểm tra trạng thái hệ thống: http://127.0.0.1:8000/health

# 2. Chạy toàn bộ kiểm thử đơn vị & tích hợp (47/47 PASS)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Chạy kiểm thử E2E trên trình duyệt thật Chromium (khi server đang chạy ở cổng 8000)
.\.venv\Scripts\python.exe scripts/e2e_smoke.py --base-url http://127.0.0.1:8000

# 4. Sinh ngữ liệu chuyên ngành cold-start (LLM + Edge-TTS) & chạy đánh giá định lượng đa môn
.\.venv\Scripts\python.exe scripts/generate_domain_corpus.py --help
.\.venv\Scripts\python.exe scripts/run_domain_eval.py --help

# 5. Tạo báo cáo đối chiếu & xác minh Transcript (HTML 3 ngôn ngữ vi / en / zh-TW)
.\.venv\Scripts\python.exe .\scripts\verify_transcripts.py `
    --notebooklm .\results\reference_powerbi.txt `
    --breeze .\benchmark_out\beam_study_20261215\breeze_int8_beam1.json `
    --paraformer .\results\paraformer_full_traditional.txt `
    --glossary .\data\glossary_powerbi.json `
    --audio .\benchmark_out\Thu_nghiem_16k.wav `
    --run-prefix powerbi
```
