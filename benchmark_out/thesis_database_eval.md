# Báo cáo Đánh giá Định lượng Hậu xử lý 3 Lớp (StudyMate Thesis Evaluation)

- **Bản chuẩn (Ground Truth):** `reference_with_punct.txt` (`601` ký tự chuẩn hóa, `39` dấu câu, `20` lượt thuật ngữ chuyên ngành)
- **Chuẩn hóa OpenCC khi đối chiếu:** `s2twp`

| Phiên bản Transcript | CER (%) | MER (%) | S / D / I | Dấu câu (Hyp/Ref) | Khôi phục dấu câu Recall (%) | Punctuation F1 (%) | KER (%) | S_kw / D_kw / I_kw | Domain Term Accuracy (%) | Term Occurrence (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layer 1: Raw ASR (Breeze INT8)** | **2.33%** | **2.01%** | 12 / 2 / 0 | 0 / 39 | 0.00% | 0.00% | **45.00%** | 9 / 0 / 0 | 60.00% (12/20) | 54.17% (13/24) |
| **Layer 2: Gemini + Glossary Normalized** | **0.00%** | **0.00%** | 0 / 0 / 0 | 40 / 39 | 100.00% | 98.73% | **5.00%** | 1 / 0 / 0 | 100.00% (20/20) | 87.50% (21/24) |

## Tổng hợp mức cải thiện từ Lớp 1 → Lớp 2
- **Giảm CER tương đối (RERR):** `+100.00%` (thay đổi tuyệt đối `-2.33%`)
- **Giảm MER tương đối (RERR của MER):** `+100.00%` (thay đổi tuyệt đối `-2.01%`)
- **Giảm KER tương đối (RERR của KER):** `+88.89%` (thay đổi tuyệt đối `-40.00%`, theo Zhang et al., IEEE Access 2026)
- **Tăng tỷ lệ khôi phục dấu câu (Recall):** `+100.00%` (`F1 +98.73%`)
- **Tăng độ chính xác thuật ngữ chuẩn (Domain Term Accuracy):** `+40.00%`
