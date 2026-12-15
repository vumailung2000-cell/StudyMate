# Báo cáo Đánh giá Định lượng Hậu xử lý 3 Lớp (StudyMate Thesis Evaluation)

- **Bản chuẩn (Ground Truth):** `reference_powerbi.txt` (`4340` ký tự chuẩn hóa, `351` dấu câu, `94` lượt thuật ngữ chuyên ngành)
- **Chuẩn hóa OpenCC khi đối chiếu:** `s2twp`

| Phiên bản Transcript | CER (%) | S / D / I | Dấu câu (Hyp/Ref) | Khôi phục dấu câu Recall (%) | Punctuation F1 (%) | KER (%) | S_kw / D_kw / I_kw | Domain Term Accuracy (%) | Term Occurrence (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layer 1: Raw ASR (Breeze INT8)** | **1.68%** | 43 / 11 / 19 | 0 / 351 | 0.00% | 0.00% | **5.32%** | 4 / 0 / 1 | 88.46% (23/26) | 94.85% (92/97) |
| **Layer 2: Gemini + Glossary Normalized** | **0.97%** | 23 / 14 / 5 | 292 / 351 | 73.79% | 80.56% | **3.19%** | 1 / 0 / 2 | 96.15% (25/26) | 98.97% (96/97) |

## Tổng hợp mức cải thiện từ Lớp 1 → Lớp 2
- **Giảm CER tương đối (RERR):** `+42.26%` (thay đổi tuyệt đối `-0.71%`)
- **Giảm KER tương đối (RERR của KER):** `+40.04%` (thay đổi tuyệt đối `-2.13%`, theo Zhang et al., IEEE Access 2026)
- **Tăng tỷ lệ khôi phục dấu câu (Recall):** `+73.79%` (`F1 +80.56%`)
- **Tăng độ chính xác thuật ngữ chuẩn (Domain Term Accuracy):** `+7.69%`
