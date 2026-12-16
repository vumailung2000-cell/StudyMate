[🇹🇼 繁體中文](README.md) | [🇻🇳 Tiếng Việt](README.vi.md)

# StudyMate — 中文專業課程學習輔助系統

**碩士論文專題：** 以 Web App 為基礎之國際學生中文專業課程學習輔助系統建置與評估  
*(Design, Implementation, and Evaluation of a Web-Based Learning Assistance System for International Students in Chinese-Taught Domain Courses)*

---

## 1. 系統架構（三層式混合架構 / 3-Layer Hybrid Architecture）

1. **地端語音辨識（Local ASR，運行於 NVIDIA GTX 1650 4GB VRAM）：**
   - 採用 `Breeze-ASR-25`（`CTranslate2 INT8` + `Silero VAD` + `Hotwords` + `OpenCC("s2tw")`，設定於 `app/config.py`），支援透過環境變數動態調整 `STUDYMATE_ASR_BEAM_SIZE`（預設 `1` 供 Web 快速推論，基準測試可設為 `5`）與 `STUDYMATE_VAD_MIN_SILENCE_MS`（預設 `600`，搭配 `speech_pad_ms=400`、`max_speech_duration_s=20`）。
   - 後端以 `FastAPI`（`app/main.py`）於 `lifespan` 單次載入模型，所有重度同步路由皆運行於執行緒池不阻塞 Event Loop，透過 `asr_lock` 序列化 GPU 推論，並以 `FFmpeg` 統一轉換課程音訊／影片為 16 kHz mono WAV。
   - **串流 SHA-256 即時快取：** `POST /transcribe` 以 1 MB 分塊串流寫入暫存檔並同步計算 `audio_sha256`（不將整檔載入 RAM），搭配 ASR 設定簽章 `pipeline_signature` 查詢 SQLite 快取；命中時毫秒級回傳 `cache_hit: True` 不觸碰 GPU（支援 `force_reprocess=true` 強制重算）。
2. **受控式 LLM 後處理（`app/llm_postprocess.py` + 動態專業領域詞典）：**
   - 整合 Gemini API 與多輪退避故障轉移機制（穩定模型鏈 `gemini-2.5-flash` → `gemini-3.5-flash-lite` → `gemini-3.6-flash` → `gemini-3.7-flash`；針對 `429` 啟用 `300s` 冷卻不重試；針對 `503`/`504`/`timeout` 啟用最多 2 輪隨機抖動退避重試 `3–4s` / `6–8s`、全數過載時回傳友善 HTTP `503`；具執行期檢查之 `thinking_level="low"` 僅啟用於非 lite 之 `gemini-3.*` 模型並於 `400` 錯誤時自動降級重試）及容錯 JSON 解析器。
   - 批次校對預設 `batch_size=60` 並配置獨立逾時（`45s`；`/ask` 與 `/summarize` 維持 `25s`），單批逾 `30` 段若遇 `503` 會自動對半拆批續跑；超過 `40` 個術語時自動依批次相關度動態篩選詞典；`POST /enhance` 亦支援由 SQLite 秒回第二層快取（`cache_hit: True`）。
   - **第一層（Raw ASR）：** 完整保留原始語音辨識逐字稿與時間軸。
   - **第二層（Controlled Proofreading）：** 補上台灣繁體中文標點符號，並經嚴格比對驗證（`validate_correction`）僅修正同音誤辨與術語錯誤，保留中英轉換（code-switching）英文詞彙且不改寫已正確通順之原句。
   - **第三層（Contextual Terminology）：** 從逐字稿中提取並驗證實際出現之專業術語（`add_extracted_term`），提供繁體標準詞、漢語拼音、英文對照、越文詞義及貼合課堂語境之白話解說。
3. **完整 Web App 學習介面（`/ui` — `app/static/index.html`，Dark Emerald 三欄式介面，支援 `vi / en / zh-TW` 三語切換）：**
   - **三語即時切換與 AI 透明提示：** 完整同步 `162` 組介面語系鍵（`UI_I18N`），支援 **繁體中文（`zh-TW`）**、**Tiếng Việt（`vi`）** 與 **English（`en`）**，保留學術守宮吉祥物與 Dark Emerald 識別色；配備右下角自動消失 Toast 通知、自訂確認視窗（`#confirmModal`）、防連點鎖定、側邊抽屜微光 Skeleton 載入與 AI 透明提醒（`ai.disclaimer`）。
   - **多元輸入模式（音訊／瀏覽器即時錄音／0% GPU 純文字筆記）：** 左欄支援「音訊檔案」與「貼上文字」雙分頁切換；音訊分頁內建瀏覽器原生 `MediaRecorder` 麥克風錄音（`#btnMicRecord`，自動封裝 `.webm`）；純文字模式自動分句（保留 `start=null, end=null` 絕不捏造時間戳）直通 `POST /enhance`，無需 GPU 即可秒速校對並提取術語。
   - **專注模式與學習快捷鍵：** 標題列支援收合／展開左側欄（`#btnToggleSidebar`，自動記憶於 `localStorage`），並內建不干擾輸入框的安全快捷鍵（`Space` 播放／暫停、`←`/`→` 倒轉／快轉 5 秒、`/` 搜尋逐字稿、`?` 快捷鍵指南、`Esc` 關閉視窗）。
   - **動態專業領域詞典選擇器（`GET /glossaries`）：** 自動載入領域詞典清單（`powerbi`、`database`、`auto`）並透過 `glossary_id` 直接串接 `POST /enhance`。
   - **課程投影片上傳與 Slide RAG（`POST /slides/parse`）：** 支援 `.pdf` 與 `.pptx`（`app/slide_parser.py`），自動擷取各頁內容與專業關鍵字，強化 `/enhance` 與 `/ask` 語境，持久儲存於 SQLite（`slide_pages_json`、`slide_keywords_json`），並提供頁內快速預覽。
   - **多輪語境式 AI 問答與純 Python RRF RAG（`POST /ask`）：** 支援最多 6 輪連續追問歷史（`history`），於長課程（`> 60` 段）採用純 Python **BM25-like + Char n-gram + RRF（$k=60$）** 重疊視窗檢索並完整保留各原始段落 `[MM:SS]` 時間戳記；融合三方知識源（逐字稿 + 跨語言 Slide RAG + 課程術語表）並落實三語防幻覺規範，提供 `[MM:SS]` 與 `[Slide N]` 可點擊引用、延伸提問建議按鈕（`suggested_questions`）、Markdown／程式碼／公式排版、一鍵**複製**與**清除對話**。
   - **高流暢度互動逐字稿與 3D 翻轉複習閃卡：** 預先編譯術語 `Map`/`RegExp` 快取（`getCompiledTermMatcher`）避免長課重複編譯；`timeupdate` 改採二分搜尋（`findSegmentIndexAtTime`）結合 `requestAnimationFrame` 僅於段落切換時更新 `.seg-active`；支援跨語言關鍵字篩選與 `<mark>` 高亮、第一／二層切換、單次生成結構化**重點摘要與 Bloom 認知層次 3D 互動翻轉閃卡**（`POST /summarize`，`temperature=0.3`，支援點擊翻面、上／下一張、進度計數、標記「已掌握」及清單模式切換），以及轉錄／校對秒數計時 `(Xs)`。
   - **本機學習紀錄與匯出（`app/database.py`）：** SQLite（`data/studymate.db`）啟用 **WAL 模式**（`PRAGMA journal_mode=WAL; synchronous=NORMAL`）與 `(audio_sha256, pipeline_signature)` 複合索引，保存課程歷史紀錄（支援載入與自訂彈窗確認刪除 `DELETE /lectures/{id}`）與累積專業詞彙本（`GET /glossary`、匯出 `CSV`）；支援匯出 `TXT`、`SRT`、`JSON` 與 **Notion／Obsidian 相容 Markdown 複習筆記（`.md`）**，並可透過 Tailscale（`start_tailscale.ps1`）建立穩定 P2P 遠端存取。
4. **量化評估與跨領域語料自動化管線：**
   - `scripts/evaluate_cer.py`：針對第一層與第二層逐字稿量化計算 **CER**、**MER（Mixed Error Rate，中文字元＋英數詞彙混合錯誤率）**、**KER（Keyword Error Rate）**、**RERR**（依循 Zhang et al., *IEEE Access*, 2026）、**標點符號 Recall / F1** 與 **Domain Term Accuracy**，並輸出 Markdown 與 CSV 報表。
   - `scripts/generate_domain_corpus.py` 與 `scripts/run_domain_eval.py`：以 LLM + `edge-tts` 自動生成冷啟動（cold-start）專業領域測試語料並執行端到端量化評估。
   - `scripts/verify_transcripts.py`：比對三方來源（`NotebookLM`、`Breeze ASR`、`Paraformer`）並輸出三語本機 HTML 驗證報告。

---

## 2. 量化實驗結果

### 2.1. Breeze ASR 25 之 `beam_size` 效能比較（Power BI 實錄課程 890.81 秒 / 約 14 分 51 秒，GTX 1650 4GB）
*(資料來源：`benchmark_out/beam_study_20261215/`，INT8、VAD=True、OpenCC=`s2t`)*

| 設定組態 | 模型載入 | 辨識耗時 | 速度倍率 | RTF | Peak VRAM | CER (`s2t`) | CER (`s2twp` 詞彙統一) | Term Recall | English Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breeze INT8 (`beam=1`)** | 2.58s | **143.32s** | **6.22x** | **0.1609** | **2,307 MB** | **1.57%** | **1.57%** | **100.00%** | 83.33% |
| **Breeze INT8 (`beam=3`)** | 2.42s | 196.48s | 4.53x | 0.2206 | 2,339 MB | 1.71% | 1.71% | **100.00%** | 83.33% |
| **Breeze INT8 (`beam=5`)** | 2.43s | 220.68s | 4.04x | 0.2477 | 2,403 MB | 1.73% | 1.73% | **100.00%** | 83.33% |

### 2.2. 全系統與主流對照模型比較（統一轉換為台灣繁體標準）

| 系統／模型 | 辨識耗時 | 速度倍率 | RTF | Peak VRAM | CER (%) | S / D / I | Term Recall | English Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StudyMate（Breeze INT8 + Gemini 三層後處理）** | ASR + 4 批次 LLM | — | — | — | **0.97%** | **23 / 14 / 5** | **100.00%** | **100.00%** |
| **Breeze-ASR-25 INT8 (`beam=1`)** | 143.32s | 6.22x | 0.1609 | 2,307 MB | 1.57% | 38 / 11 / 19 | 96.15%–100% | 83.33% |
| **Qwen3-ASR-0.6B (FP16)** | 359.23s | 2.48x | 0.4033 | 2,247 MB | 3.34% | 97 / 40 / 8 | 96.15% | 100.00% |
| **FunASR Paraformer** | — | — | — | — | 4.22% | 121 / 49 / 13 | 84.62% | 91.67% |
| **SenseVoiceSmall** | — | — | — | — | 5.18% | 130 / 71 / 24 | 92.31% | 83.33% |

### 2.3. 跨兩大專業領域之第一層 → 第二層後處理對照評估
*(對照標準化採用 OpenCC `s2twp`；冷啟動語料建置與 KER／RERR 指標依循 Zhang et al., IEEE Access, 2026)*

| 專業領域與語料來源 | 逐字稿版本 | CER (%) | RERR (CER) | MER (%) | KER (%) | RERR (KER) | Punctuation F1 (%) | Domain Term Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Power BI（商業智慧）**<br>真實課堂錄音（`4,340` 標準化字元、`351` 標點、`94` 術語人次）<br>*報告來源：* `benchmark_out/thesis_layer1_vs_layer2_eval.md` | Layer 1（Raw ASR）<br>**Layer 2（Gemini + Glossary）** | 1.68%<br>**0.97%** | **+42.26%**<br>(`-0.71%`) | —<br>— | 5.32%<br>**3.19%** | **+40.04%**<br>(`-2.13%`) | 0.00%<br>**80.56%** | 88.46% (`23/26`)<br>**96.15% (`25/26`)** |
| **資料庫系統（Database Systems）**<br>LLM + Edge-TTS 自動生成冷啟動語料（`601` 字元、`39` 標點、`20` 術語人次）<br>*報告來源：* `benchmark_out/thesis_database_eval.md` | Layer 1（Raw ASR）<br>**Layer 2（Gemini + Glossary）** | 2.33%<br>**0.00%** | **+100.00%**<br>(`-2.33%`) | 2.01%<br>**0.00%** (`RERR +100%`) | 45.00%<br>**5.00%** | **+88.89%**<br>(`-40.00%`) | 0.00%<br>**98.73%** | 60.00% (`12/20`)<br>**100.00% (`20/20`)** |

---

## 3. 測試驗證與品質保證（Quality Assurance）

| 測試項目 | 工具與驗證範圍 | 驗證結果 |
| :--- | :--- | :---: |
| **單元與整合測試**（`tests/`） | SQLite WAL／SHA-256 與第二層快取、多輪 `503` 退避與自動拆批、`thinking_level`、純 Python RRF RAG、MER 指標、Slide 解析器、詞典 API、多輪問答、0% GPU 純文字無時間戳模式、跨領域語料生成 | **65 / 65 PASS** |
| **Playwright 真實瀏覽器 E2E 測試**（`scripts/e2e_smoke.py`） | `responsive_mascots`（`1440×900` 與 `390×844` 無橫向溢出 + 3 張吉祥物圖片載入）、`i18n`（三語、Favicon、`ai.disclaimer`、`#glossarySelect`）、`slide_upload`、`transcript_search`、`enhance`、`ask_citation`、`summarize_history`（3D 閃卡 + 專注模式 + `#confirmModal` + Toast）、`text_mode_md`（0% GPU + `.md` 匯出）、`console_net` | **9 / 9 PASS**<br>（`0` Console / HTTP `500`/`422` 錯誤） |

---

## 4. 安裝與快速啟動指南（PowerShell）

```powershell
# 0. 環境設定：依 .env.example 建立 .env 並填入 GEMINI_API_KEY
Copy-Item .env.example .env

# 1. 啟動 StudyMate Web App
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 學習介面網址：http://127.0.0.1:8000/ui
# 系統健康檢查：http://127.0.0.1:8000/health

# 2. 執行完整單元與整合測試（65/65 PASS）
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. 執行 Playwright 真實瀏覽器 E2E 驗收測試（需先啟動 port 8000 伺服器）
.\.venv\Scripts\python.exe scripts/e2e_smoke.py --base-url http://127.0.0.1:8000

# 4. 生成跨領域冷啟動語料（LLM + Edge-TTS）並執行跨科量化評估
.\.venv\Scripts\python.exe scripts/generate_domain_corpus.py --help
.\.venv\Scripts\python.exe scripts/run_domain_eval.py --help

# 5. 產生三方逐字稿比對驗證報告（繁體中文 / 越文 / 英文 HTML）
.\.venv\Scripts\python.exe .\scripts\verify_transcripts.py `
    --notebooklm .\results\reference_powerbi.txt `
    --breeze .\benchmark_out\beam_study_20261215\breeze_int8_beam1.json `
    --paraformer .\results\paraformer_full_traditional.txt `
    --glossary .\data\glossary_powerbi.json `
    --audio .\benchmark_out\Thu_nghiem_16k.wav `
    --run-prefix powerbi
```
