[🇹🇼 繁體中文](README.md) | [🇻🇳 Tiếng Việt](README.vi.md)

# StudyMate — 中文專業課程學習輔助系統

**Đề tài Luận văn Thạc sĩ:** 以 Web App 為基礎之國際學生中文專業課程學習輔助系統建置與評估  
*(Xây dựng và đánh giá hệ thống Web App hỗ trợ học tập các môn chuyên ngành bằng tiếng Trung cho sinh viên quốc tế tại Đài Loan)*

---

## 1. Kiến trúc hệ thống (Kiến trúc lai 3 lớp / 3-Layer Hybrid Architecture)

1. **Local ASR (Offline trên NVIDIA GTX 1650 4GB VRAM):**
   - Mô hình: `Breeze-ASR-25` (`CTranslate2 INT8` + `Silero VAD` + `Hotwords` + `OpenCC("s2tw")`, cấu hình tại `app/config.py`), hỗ trợ tùy chỉnh động qua biến môi trường `STUDYMATE_ASR_BEAM_SIZE` (mặc định `1` cho Web tốc độ cao, đặt `5` khi benchmark) và `STUDYMATE_VAD_MIN_SILENCE_MS` (mặc định `600`, kèm `speech_pad_ms=400`, `max_speech_duration_s=20`).
   - Backend: `FastAPI` (`app/main.py`) nạp model một lần trong `lifespan`, toàn bộ route nặng chạy đồng bộ trên threadpool không khóa Event Loop, khóa luồng GPU bằng `asr_lock`, chuẩn hóa âm thanh/video qua `FFmpeg` (16 kHz mono WAV).
   - **Cache `SHA-256` tức thì không tốn RAM:** `POST /transcribe` đọc tệp tải lên theo từng khối 1 MB để vừa ghi tệp tạm vừa tính `audio_sha256`, đối chiếu chữ ký ASR `pipeline_signature` trong SQLite; khi khớp trả về ngay JSON đầy đủ kèm `cache_hit: True` trong vài mili-giây không chạm GPU (hỗ trợ `force_reprocess=true` để ép chạy lại).
2. **Hậu xử lý LLM có kiểm soát (`app/llm_postprocess.py` + Từ điển chuyên ngành động):**
   - Tích hợp Gemini API với chuỗi failover ổn định (`gemini-2.5-flash` → `gemini-3.5-flash-lite` → `gemini-3.6-flash` → `gemini-3.7-flash`), multi-round backoff có jitter khi gặp `503`/`504`/`timeout` (tối đa 2 vòng bổ sung nghỉ `3–4s` rồi `6–8s`, bỏ qua model đã `429` hết quota, trả mã HTTP `503` thân thiện khi toàn bộ model quá tải), kiểm tra runtime `thinking_level="low"` chỉ cho `gemini-3.*` không `lite` (tự thử lại nếu lỗi `400`) và bộ phân tích JSON chống lỗi cú pháp.
   - Gom lô `batch_size=60` với timeout riêng (`45s` cho hậu kỳ lô; `25s` cho `/ask` & `/summarize`), tự động tách đôi lô `> 30` đoạn nếu gặp `503`; tự động chọn lọc động 40 thuật ngữ liên quan nhất khi từ điển `> 40` mục; `POST /enhance` hỗ trợ trả ngay cache Lớp 2 từ SQLite (`cache_hit: True`) khi `lecture_id` khớp `glossary_id` và từ khóa.
   - **Layer 1 (Raw ASR):** Bảo toàn nguyên vẹn văn bản nhận diện gốc và mốc thời gian.
   - **Layer 2 (Controlled Proofreading):** Bổ sung dấu câu Phồn thể Đài Loan, chỉ sửa lỗi đồng âm/thuật ngữ có kiểm chứng (`validate_correction`), giữ nguyên từ tiếng Anh ở điểm chuyển mã Hoa–Anh (code-switching) và không viết lại câu đã đúng.
   - **Layer 3 (Contextual Terminology):** Trích xuất thuật ngữ chuyên ngành đã đối chiếu thực tế trên câu (`add_extracted_term`), kèm Pinyin, tiếng Anh, nghĩa tiếng Việt và giải thích theo ngữ cảnh bài giảng.
3. **Tính năng Web App đã hoàn thiện (`/ui` — `app/static/index.html`, giao diện Dark Emerald 3 cột, hỗ trợ 3 ngôn ngữ `vi / en / zh-TW`):**
   - **Đa ngôn ngữ toàn diện, Toast & Custom Modal:** Đồng bộ `162` khóa giao diện (`UI_I18N`) cho **Tiếng Việt (`vi`)**, **English (`en`)** và **繁體中文 (`zh-TW`)**, giữ nguyên bộ linh vật Thằn Lằn Học Thuật và bảng màu Dark Emerald; tích hợp hệ thống Toast tự ẩn sau `3.5s`, hộp thoại xác nhận tùy biến (`#confirmModal`), khóa chống bấm đúp, hiệu ứng Skeleton shimmer và dòng cảnh báo minh bạch AI (`ai.disclaimer`).
   - **Đa chế độ đầu vào (Audio / Ghi âm micro trực tiếp / Dán văn bản 0% GPU):** Cột trái có 2 tab chuyển nhanh **Tệp âm thanh** | **Dán văn bản**; hỗ trợ ghi âm trực tiếp qua `MediaRecorder` (`#btnMicRecord`, tự đóng gói `.webm`) và chế độ dán văn bản tiếng Trung tự tách câu (`start=null, end=null`, không bịa mốc thời gian) gọi thẳng `POST /enhance` không chạm GPU.
   - **Focus Mode & Phím tắt học tập:** Nút thu gọn/mở rộng cột trái (`#btnToggleSidebar`, tự lưu `localStorage`) cho màn hình laptop 13–14 inch cùng bộ phím tắt an toàn (`Space` phát/tạm dừng, `←`/`→` tua ±5s, `/` tìm nhanh phụ đề, `?` mở bảng hướng dẫn, `Esc` đóng hộp thoại).
   - **Bộ chọn từ điển chuyên ngành động (`GET /glossaries`):** Tự động nạp danh sách từ điển môn học (`powerbi`, `database`, `auto`) và nối trực tiếp `glossary_id` vào `POST /enhance`.
   - **Nạp Slide bài giảng & Slide RAG (`POST /slides/parse`):** Hỗ trợ tệp `.pdf` và `.pptx` (`app/slide_parser.py`), tự trích xuất nội dung từng trang cùng từ khóa chuyên ngành để cung cấp ngữ cảnh cho `/enhance` và `/ask`, lưu trữ bền vững trong SQLite (`slide_pages_json`, `slide_keywords_json`) và cho phép xem nhanh nội dung từng trang Slide ngay trên giao diện.
   - **Hỏi đáp AI đa lượt & RRF RAG thuần Python (`POST /ask`):** Hỗ trợ lịch sử hội thoại nối tiếp (`history` tối đa 6 lượt); với bài giảng dài (`> 60` đoạn), truy xuất ngữ cảnh bằng **BM25-like + Char n-gram + RRF ($k=60$)** thuần Python trên cụm đoạn chồng lấp và giữ nguyên mốc `[MM:SS]` từng đoạn gốc; kết hợp 3 nguồn (Transcript + Slide RAG liên ngôn ngữ + Thuật ngữ), siết chống bịa đặt 3 ngôn ngữ, trích dẫn bấm được `[MM:SS]` + `[Slide N]`, chip câu hỏi gợi ý (`suggested_questions`), định dạng markdown/mã/công thức, nút **Sao chép** và **Xóa hội thoại**.
   - **Tối ưu hiệu năng DOM & Thẻ lật 3D Flashcards chuẩn Bloom:** Biên dịch `Map`/`RegExp` thuật ngữ một lần mỗi khi đổi dữ liệu (`getCompiledTermMatcher`); sự kiện `timeupdate` dùng tìm kiếm nhị phân (`findSegmentIndexAtTime`) + `requestAnimationFrame` chỉ cập nhật `.seg-active` khi đổi đoạn; thanh tìm kiếm nhanh liên ngôn ngữ kèm tô sáng `<mark>`, chuyển đổi Layer 1–2, khung **Tóm tắt cấu trúc & Thẻ ôn tập lật 3D Bloom** (`POST /summarize`, `temperature=0.3`, lật Mặt trước ↔ Mặt sau, điều hướng `Trước / Tiếp`, đánh dấu `Đã thuộc` và chuyển nhanh sang chế độ Danh sách), cùng bộ đếm giây `(Xs)`.
   - **Lưu trữ SQLite WAL & Xuất Sổ tay Markdown (`app/database.py`):** SQLite cục bộ (`data/studymate.db`) bật **WAL mode** (`PRAGMA journal_mode=WAL; synchronous=NORMAL`) và index `(audio_sha256, pipeline_signature)`, lưu lịch sử bài giảng (mở lại & xóa qua `#confirmModal` + `DELETE /lectures/{id}`) và sổ tay thuật ngữ tích lũy (`GET /glossary`, xuất `CSV`), xuất học liệu `TXT`, `SRT`, `JSON` và **Sổ tay Ôn tập Markdown (`.md` chuẩn Notion / Obsidian)**; hỗ trợ truy cập P2P ổn định qua Tailscale (`start_tailscale.ps1`).
4. **Đánh giá định lượng & Ngữ liệu đa môn học:**
   - `scripts/evaluate_cer.py`: Đánh giá định lượng Lớp 1 vs. Lớp 2 với các chỉ số **CER**, **MER (Mixed Error Rate cho chuyển mã Hoa–Anh)**, **KER (Keyword Error Rate)**, **RERR** (chuẩn Zhang et al., *IEEE Access*, 2026), **Punctuation Recall / F1** và **Domain Term Accuracy** (xuất Markdown & CSV).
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

| Lĩnh vực & Nguồn ngữ liệu | Phiên bản | CER (%) | RERR (CER) | MER (%) | KER (%) | RERR (KER) | Punctuation F1 (%) | Domain Term Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Power BI (商業智慧)**<br>Âm thanh lớp học thực tế (`4,340` ký tự, `351` dấu câu, `94` lượt thuật ngữ)<br>*Nguồn:* `benchmark_out/thesis_layer1_vs_layer2_eval.md` | Layer 1 (Raw ASR)<br>**Layer 2 (Gemini + Glossary)** | 1.68%<br>**0.97%** | **+42.26%**<br>(`-0.71%`) | —<br>— | 5.32%<br>**3.19%** | **+40.04%**<br>(`-2.13%`) | 0.00%<br>**80.56%** | 88.46% (`23/26`)<br>**96.15% (`25/26`)** |
| **Hệ quản trị CSDL (資料庫系統)**<br>Ngữ liệu sinh tự động LLM + Edge-TTS (`601` ký tự, `39` dấu câu, `20` lượt thuật ngữ)<br>*Nguồn:* `benchmark_out/thesis_database_eval.md` | Layer 1 (Raw ASR)<br>**Layer 2 (Gemini + Glossary)** | 2.33%<br>**0.00%** | **+100.00%**<br>(`-2.33%`) | 2.01%<br>**0.00%** (`RERR +100%`) | 45.00%<br>**5.00%** | **+88.89%**<br>(`-40.00%`) | 0.00%<br>**98.73%** | 60.00% (`12/20`)<br>**100.00% (`20/20`)** |

---

## 3. Kiểm thử & Chất lượng (Quality Assurance)

| Hạng mục kiểm thử | Công cụ / Phạm vi | Trạng thái |
| :--- | :--- | :---: |
| **Unit & Integration Tests** (`tests/`) | SQLite WAL / SHA-256 & Layer 2 cache, multi-round `503` backoff & tách lô, `thinking_level`, RRF RAG thuần Python, chỉ số MER, Slide parser, Glossary API, Multi-turn Q&A, chế độ Dán văn bản 0% GPU (`start=None`), Domain corpus | **65 / 65 PASS** |
| **Playwright E2E trên trình duyệt thật** (`scripts/e2e_smoke.py`) | `responsive_mascots` (`1440×900` & `390×844` không tràn ngang + 3 ảnh linh vật), `i18n` (3 ngôn ngữ + Favicon + `ai.disclaimer` + `#glossarySelect`), `slide_upload`, `transcript_search`, `enhance`, `ask_citation`, `summarize_history` (3D Flashcards + Focus Mode + `#confirmModal` + Toast), `text_mode_md` (0% GPU + xuất `.md`), `console_net` | **9 / 9 PASS**<br>(`0` console / HTTP `500`/`422`) |

---

## 4. Hướng dẫn cài đặt & khởi chạy nhanh (PowerShell)

```powershell
# 0. Cấu hình môi trường: tạo .env từ .env.example và điền GEMINI_API_KEY
Copy-Item .env.example .env

# 1. Khởi động Web App StudyMate
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# Mở giao diện học tập tại: http://127.0.0.1:8000/ui
# Kiểm tra trạng thái hệ thống: http://127.0.0.1:8000/health

# 2. Chạy toàn bộ kiểm thử đơn vị & tích hợp (65/65 PASS)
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
