# StudyMate — 中文專業課程學習輔助系統

**Master's Thesis Project:** 以 Web App 為基礎之國際學生中文專業課程學習輔助系統建置與評估  
*(Xây dựng và đánh giá hệ thống Web App hỗ trợ học tập các môn chuyên ngành bằng tiếng Trung cho sinh viên quốc tế tại Đài Loan)*

---

## 1. Kiến trúc hệ thống (3-Layer Hybrid Architecture)

1. **Local ASR (Offline trên NVIDIA GTX 1650 4GB VRAM):**
   - Mô hình: `Breeze-ASR-25` (`CTranslate2 INT8` + `Silero VAD` + `Hotwords` + `OpenCC`, cấu hình tại `app/config.py`).
   - Backend: `FastAPI` (`app/main.py`) nạp model một lần trong `lifespan`, khóa luồng GPU bằng `asr_lock`, chuyển đổi âm thanh/video qua `FFmpeg` (16 kHz mono WAV).
2. **Controlled LLM Post-Processing (`app/llm_postprocess.py` + `data/glossary_powerbi.json`):**
   - **Layer 1 (Raw ASR):** Bảo toàn nguyên vẹn văn bản nhận diện gốc và mốc thời gian.
   - **Layer 2 (Controlled Proofreading):** Bổ sung dấu câu Phồn thể Đài Loan, sửa lỗi đồng âm/code-switching có kiểm chứng đối chiếu (`validate_correction`), chuẩn hóa bí danh thuật ngữ mà không viết lại ý giảng viên.
   - **Layer 3 (Contextual Terminology):** Trích xuất thuật ngữ chuyên ngành đã đối chiếu thực tế trên câu (`add_extracted_term`), kèm Pinyin, tiếng Anh, nghĩa tiếng Việt và giải thích theo ngữ cảnh bài giảng.
3. **Web App (`/ui` – `app/static/index.html`) & Lưu trữ học tập (`app/database.py`):**
   - Giao diện 3 cột hỗ trợ **3 ngôn ngữ (`vi` / `en` / `zh-TW`)**: tải bài giảng & nhập từ khóa slide / trình phát audio dạng sóng đồng bộ mốc thời gian, chuyển đổi Layer 1–2 & khung thu gọn **Tóm tắt cấu trúc + Thẻ ôn tập (Flashcards)** (`POST /summarize`) / thẻ thuật ngữ, nhật ký AI sửa lỗi & **Hỏi đáp AI theo ngữ cảnh kèm trích dẫn `[MM:SS]`** (`POST /ask`).
   - Lưu trữ cục bộ bằng **SQLite (`data/studymate.db`)**: tự động lưu lịch sử bài giảng (`GET /lectures`, `GET /lectures/{id}`) và tích lũy sổ tay thuật ngữ qua các buổi học kèm xuất CSV ôn tập (`GET /glossary`, `GET /glossary/export.csv`).
   - Xuất kết quả học tập: `TXT`, `SRT` (hỗ trợ cả phụ đề gốc và phụ đề Layer 2 đã chuẩn hóa), `JSON` đầy đủ.
4. **Đánh giá định lượng & Đối chiếu xác minh Luận văn:**
   - `scripts/evaluate_cer.py`: Đánh giá định lượng Lớp 1 (ASR gốc) vs Lớp 2 (Gemini + Glossary) về **CER**, **Tỷ lệ khôi phục dấu câu (Recall / F1)** và **Domain Term Accuracy**, xuất trực tiếp ra bảng Markdown (`benchmark_out/thesis_layer1_vs_layer2_eval.md`) và CSV.
   - `StudyMate Transcript Verification` (`scripts/verify_transcripts.py`): Đối chiếu 3 nguồn (`NotebookLM`, `Breeze ASR`, `Paraformer`), xuất báo cáo HTML cục bộ 3 ngôn ngữ (`vi` / `en` / `zh-TW`).

---

## 2. Kết quả thực nghiệm định lượng (Bài giảng Power BI 890.81 giây / ~14p51s, GTX 1650 4GB)

### 2.1. So sánh cấu hình `beam_size` trên Breeze ASR 25 (INT8, VAD=True, OpenCC=`s2t`)
*(Nguồn dữ liệu: `benchmark_out/beam_study_20261215/`)*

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

---

## 3. Hướng dẫn khởi chạy nhanh (PowerShell)

```powershell
# 1. Khởi động Web App StudyMate (sau khi cấu hình .env theo .env.example)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# Mở giao diện học tập tại: http://127.0.0.1:8000/ui
# Kiểm tra trạng thái hệ thống: http://127.0.0.1:8000/health

# 2. Tạo báo cáo đối chiếu & xác minh Transcript (HTML 3 ngôn ngữ vi / en / zh-TW)
.\.venv\Scripts\python.exe .\scripts\verify_transcripts.py `
    --notebooklm .\results\reference_powerbi.txt `
    --breeze .\benchmark_out\beam_study_20261215\breeze_int8_beam1.json `
    --paraformer .\results\paraformer_full_traditional.txt `
    --glossary .\data\glossary_powerbi.json `
    --audio .\benchmark_out\Thu_nghiem_16k.wav `
    --run-prefix powerbi

# 3. Chạy toàn bộ kiểm thử tự động (Unit + Integration + Multilingual HTML)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
