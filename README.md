# StudyMate — 中文專業課程學習輔助系統

**Master's Thesis Project:** 以 Web App 為基礎之國際學生中文專業課程學習輔助系統建置與評估  
*(Xây dựng và đánh giá hệ thống Web App hỗ trợ học tập các môn chuyên ngành bằng tiếng Trung cho sinh viên quốc tế)*

## Kiến trúc hệ thống (Hybrid Architecture)
1. **Local ASR (Offline trên GTX 1650 4GB VRAM):** `Breeze-ASR-25 (CTranslate2 INT8)` + `VAD` + `OpenCC (s2tw)` xử lý nhận diện giọng nói tiếng Trung–Anh (code-switching) và tạo mốc thời gian.
2. **Controlled LLM Post-Processing (3-Layer Architecture):** Sử dụng `Gemini API` kết hợp từ điển thuật ngữ chuyên ngành (`data/glossary_powerbi.json`) để:
   - **Layer 1:** Giữ nguyên bản ghi ASR gốc.
   - **Layer 2:** Thêm dấu câu, sửa lỗi đồng âm có nhật ký đối chiếu (`corrections`), không viết lại ý giảng viên.
   - **Layer 3:** Trích xuất thuật ngữ chuyên ngành kèm Pinyin, tiếng Anh và giải thích tiếng Việt theo ngữ cảnh.
3. **Web App (FastAPI + UI):** Giao diện tải bài giảng, xem bản ghi 3 lớp, tra cứu thuật ngữ và tải TXT/SRT/JSON.

## Kết quả thử nghiệm sơ bộ (File bài giảng Power BI 14 phút 51 giây)
| Mô hình | Thiết bị | Thời gian chạy | Tốc độ | RTF | Peak VRAM | Dấu câu |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Breeze-ASR-25 (INT8)** | GTX 1650 (4GB) | 248.29s | 3.59x | 0.2787 | 2,915 MB | 0 (cần hậu kỳ) |
| **Qwen3-ASR-0.6B (FP16)** | GTX 1650 (4GB) | 359.23s | 2.48x | 0.4033 | 2,247 MB | 317 |
| **Breeze INT8 + Gemini Post-Process** | Hybrid | +4 lô API | — | — | — | Đầy đủ (sửa 42 lỗi, trích 24 thuật ngữ) |

## Tiến độ hiện tại
- [x] Khảo sát & benchmark các mô hình ASR (Paraformer, SenseVoiceSmall, Whisper Small, Breeze ASR 25, Qwen3-ASR-0.6B)
- [x] Xây dựng Backend FastAPI (`/transcribe`, `/enhance`, `/ui`)
- [x] Xây dựng pipeline hậu kỳ 3 lớp & trích xuất thuật ngữ có nhật ký sửa lỗi
- [ ] Nâng cấp giao diện học tập & đóng gói PWA
- [ ] Tích hợp RAG đọc slide bài giảng (PDF/PPTX) và hỏi đáp
- [ ] Đánh giá định lượng (CER, KER) và thực nghiệm người dùng (SUS)