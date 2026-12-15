# StudyMate — 中文專業課程學習輔助系統

**Master's Thesis Project / 碩士論文專題：**  
**以 Web App 為基礎之國際學生中文專業課程學習輔助系統建置與評估**  
*(Xây dựng và đánh giá hệ thống Web App hỗ trợ học tập các môn chuyên ngành bằng tiếng Trung cho sinh viên quốc tế tại Đài Loan)*

---

## 1. Kiến trúc hệ thống (3-Layer Hybrid Architecture) / 系統架構（三層混合架構）

### 1.1 Local ASR — Nhận diện giọng nói cục bộ (Offline trên NVIDIA GTX 1650 4GB VRAM) / 本地端離線語音辨識
* **Tiếng Việt:**
  * **Mô hình:** `Breeze-ASR-25` (CTranslate2 INT8 + Silero VAD + Hotwords + OpenCC, cấu hình tại `app/config.py`).
  * **Backend:** `FastAPI` (`app/main.py`) nạp mô hình một lần trong `lifespan`, khóa luồng GPU bằng `asr_lock` để tránh xung đột bộ nhớ, và chuẩn hóa âm thanh/video đầu vào qua FFmpeg (`16 kHz mono WAV`).
* **繁體中文：**
  * **語音模型：** 採用 `Breeze-ASR-25`（結合 CTranslate2 INT8 量化、Silero VAD 語音活動偵測、專業熱詞 Hotwords 與 OpenCC 繁簡轉換，參數設定於 `app/config.py`）。
  * **後端架構：** 基於 `FastAPI`（`app/main.py`），於伺服器啟動生命週期（`lifespan`）僅載入一次模型，透過 `asr_lock` 執行緒鎖避免 4GB VRAM 溢位，並利用 FFmpeg 自動將音訊／視訊轉檔為 `16 kHz 單聲道 WAV`。

### 1.2 Controlled LLM Post-Processing — Hậu xử lý LLM có kiểm soát (`app/llm_postprocess.py` + `data/glossary_powerbi.json`) / 受控大型語言模型後處理機制
* **Tiếng Việt:**
  * **Layer 1 (Raw ASR):** Bảo toàn nguyên vẹn văn bản nhận diện gốc và mốc thời gian từng câu.
  * **Layer 2 (Controlled Proofreading):** Bổ sung dấu câu chuẩn Phồn thể Đài Loan, sửa lỗi đồng âm và từ ghép Anh–Trung (code-switching) có kiểm chứng đối chiếu (`validate_correction`), chuẩn hóa bí danh thuật ngữ mà không viết lại hay làm sai lệch ý giảng viên.
  * **Layer 3 (Contextual Terminology):** Trích xuất thuật ngữ chuyên ngành đã đối chiếu thực tế xuất hiện trong câu (`add_extracted_term`), kèm phiên âm Pinyin, thuật ngữ tiếng Anh, nghĩa tiếng Việt và giải thích theo ngữ cảnh bài giảng.
* **繁體中文：**
  * **第一層（Layer 1 — 原始辨識逐字稿）：** 完整保留 ASR 原始辨識結果與各語句時間戳記，不作任何更動。
  * **第二層（Layer 2 — 受控校對與台灣正體化）：** 補全台灣繁體中文標點符號，針對同音字與中英夾雜（Code-switching）錯誤進行修正，並透過程式驗證機制（`validate_correction`）防止模型產生幻覺或擅自改寫授課原意，同時統一專業術語別名。
  * **第三層（Layer 3 — 語境化專業術語解析）：** 透過 `add_extracted_term` 萃取句中實際出現且經詞彙表／語境核實之專業術語，提供漢語拼音（Pinyin）、英文對照、越南語釋義及課堂情境說明。

### 1.3 Web App Giao diện học tập (`/ui` – `app/static/index.html`) / 學習輔助網頁介面
* **Tiếng Việt:**
  * **Giao diện 3 cột:** Cột tải bài giảng & nhập từ khóa slide / Cột trình phát audio đồng bộ mốc thời gian & chuyển đổi qua lại Layer 1–2 / Cột thẻ thuật ngữ chuyên ngành & nhật ký các vị trí AI đã sửa lỗi.
  * **Xuất kết quả học tập:** Hỗ trợ tải về định dạng `TXT`, phụ đề `SRT` (cả bản gốc Layer 1 và bản chuẩn hóa Layer 2), và `JSON` đầy đủ 3 lớp dữ liệu.
* **繁體中文：**
  * **三欄式互動介面：** 整合「課程音檔上傳與投影片關鍵字輸入」、「音訊播放器（支援點擊語句或術語跳轉時間軸）與 Layer 1–2 切換對照」，以及「專業術語卡片與 AI 修正紀錄檢視」。
  * **學習成果匯出：** 支援匯出純文字檔（`TXT`）、時間軸字幕檔（`SRT`，包含原始與校對後雙版本）及完整三層結構化資料（`JSON`）。

### 1.4 Công cụ đối chiếu & xác minh độc lập (`StudyMate Transcript Verification`) / 獨立多源逐字稿比對與驗證工具
* **Tiếng Việt:**
  * Đối chiếu đồng thời 3 nguồn văn bản (NotebookLM, Breeze ASR, Paraformer), phân loại 5 mức độ đồng thuận, gắn cờ thuật ngữ/bí danh/code-switching và xuất báo cáo HTML cục bộ hỗ trợ 3 ngôn ngữ giao diện (`vi` / `en` / `zh-TW`) kèm trình phát audio kiểm chứng (`scripts/verify_transcripts.py`, hướng dẫn chi tiết tại `docs/transcript_verification_guide.md`).
* **繁體中文：**
  * 支援三方來源（NotebookLM、Breeze ASR、Paraformer）逐句對齊與比對，自動劃分五種一致性等級並標記專業術語、別名及中英夾雜片段；可生成離線互動式 HTML 驗證報告，支援三語介面切換（`vi` / `en` / `zh-TW`）與音訊即時回放核對（主程式：`scripts/verify_transcripts.py`；操作說明：`docs/transcript_verification_guide.md`）。

---

## 2. Kết quả thực nghiệm định lượng / 量化實驗結果

* **Điều kiện đo / 測試環境與資料：** Bài giảng môn Power BI thực tế dài **890.81 giây (~14 phút 51 giây)**, chạy trên GPU **NVIDIA GeForce GTX 1650 (4GB VRAM)** (`benchmark_out/beam_study_20261215/`).

### 2.1 So sánh cấu hình `beam_size` trên Breeze ASR 25 (INT8, VAD=True, OpenCC=s2t) / `beam_size` 參數比較實驗

| Cấu hình / 模型設定 | Nạp model / 載入時間 | Thời gian nhận diện / 辨識耗時 | Tốc độ / 加速倍率 | RTF | Peak VRAM / 峰值顯存 | CER (`s2t`) | CER (`s2twp` đồng bộ từ vựng / 詞彙對齊) | Term Recall / 術語召回率 | English Recall / 英文召回率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breeze INT8 (`beam=1`)** | 2.58s | 143.32s | 6.22x | 0.1609 | 2,307 MB | **1.57%** | **1.57%** | **100.00%** | 83.33% |
| **Breeze INT8 (`beam=3`)** | 2.42s | 196.48s | 4.53x | 0.2206 | 2,339 MB | 1.71% | 1.71% | 100.00% | 83.33% |
| **Breeze INT8 (`beam=5`)** | 2.43s | 220.68s | 4.04x | 0.2477 | 2,403 MB | 1.73% | 1.73% | 100.00% | 83.33% |

### 2.2 So sánh toàn hệ thống với các mô hình đối chiếu (Chuẩn hóa đồng bộ Phồn thể Đài Loan) / 系統整體與基準模型效能比較（統一台灣繁體標準）

| Hệ thống / Mô hình / 系統與模型 | Thời gian chạy / 執行時間 | Tốc độ / 加速倍率 | RTF | Peak VRAM / 峰值顯存 | CER (%) / 字元錯誤率 | S / D / I *(Thay thế / Xóa / Chèn)* | Term Recall / 術語召回率 | English Recall / 英文召回率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StudyMate (Breeze INT8 + Gemini 3-Layer)** | ASR + 4 lô LLM *(批次)* | — | — | — | **0.97%** | **23 / 14 / 5** | **100.00%** | **100.00%** |
| **Breeze-ASR-25 INT8 (`beam=1`)** | 143.32s | 6.22x | 0.1609 | 2,307 MB | 1.57% | 38 / 11 / 19 | 96.15%–100% | 83.33% |
| **Qwen3-ASR-0.6B (FP16)** | 359.23s | 2.48x | 0.4033 | 2,247 MB | 3.34% | 97 / 40 / 8 | 96.15% | 100.00% |
| **FunASR Paraformer** | — | — | — | — | 4.22% | 121 / 49 / 13 | 84.62% | 91.67% |
| **SenseVoiceSmall** | — | — | — | — | 5.18% | 130 / 71 / 24 | 92.31% | 83.33% |

---

## 3. Hướng dẫn khởi chạy nhanh (PowerShell) / 快速啟動指南（PowerShell）

### 3.1 Khởi động Web App StudyMate (sau khi cấu hình `.env` theo `.env.example`) / 啟動 StudyMate 網頁應用程式
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
