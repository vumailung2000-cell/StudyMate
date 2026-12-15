# Hướng dẫn sử dụng StudyMate Transcript Verification

Công cụ **StudyMate Transcript Verification** giúp đối chiếu tối đa 3 nguồn bản chép lời (**NotebookLM**, **Breeze ASR**, **Paraformer**) của cùng một bài giảng tiếng Trung – Anh, đánh dấu nhanh các đoạn khác biệt, thuật ngữ chuyên ngành và hỗ trợ nghe lại từng đoạn âm thanh trên trình duyệt cục bộ.

> **Nguyên tắc quan trọng:** Công cụ chỉ hỗ trợ rà soát và phát hiện điểm nghi ngờ, **không** tự kết luận đa số là đáp án đúng tuyệt đối và **không** tự chuyển trạng thái sang *Đã xác minh*. Transcript gốc luôn được giữ nguyên.

---

## 1. Cách chạy bằng PowerShell và tạo báo cáo mới

Mỗi lần chạy, công cụ tự động tạo một thư mục mới dưới `verification_out/` (ví dụ `powerbi_20261215_01`, `_02`, `_03`…) nên **không bao giờ ghi đè** kết quả cũ.

```powershell
# Chạy đối chiếu 3 nguồn (dùng Python của môi trường ảo .venv)
.\.venv\Scripts\python.exe .\scripts\verify_transcripts.py `
    --notebooklm .\results\reference_powerbi.txt `
    --breeze .\benchmark_out\breeze_int8.json `
    --paraformer .\results\paraformer_full_traditional.txt `
    --glossary .\data\glossary_powerbi.json `
    --audio .\benchmark_out\Thu_nghiem_16k.wav `
    --run-prefix powerbi
```

**Chạy chỉ với 2 nguồn (khi chưa có Paraformer):** bỏ tham số `--paraformer`.

**Mở rộng cho môn học khác:** thay `--glossary` bằng file từ điển JSON của môn đó và đổi `--run-prefix` (ví dụ `--run-prefix statistics`).

**Các file được tạo trong thư mục kết quả:**
- `comparison_report.html`: Giao diện đối chiếu 3 ngôn ngữ (`vi` / `en` / `zh-TW`), mở trực tiếp trên Chrome/Edge.
- `comparison.json`: Dữ liệu đối chiếu đầy đủ (kèm SHA-256, `opencc_config`, quy tắc chuẩn hóa, độ tin cậy căn chỉnh).
- `verification_summary.json`: Tóm tắt thống kê nhanh của lần chạy.
- `review_items.csv`: Bảng CSV có thể mở bằng Excel để lọc/báo cáo.

**Chạy bộ kiểm thử tự động:**
```powershell
.\.venv\Scripts\python.exe -m unittest -v tests/test_transcript_verification.py
```

---

## 2. Cách mở và sử dụng báo cáo HTML

```powershell
# Thay tên thư mục bằng thư mục mới nhất vừa tạo
Start-Process .\verification_out\powerbi_20261215_03\comparison_report.html
```

1. **Chuyển ngôn ngữ giao diện:** Chọn `Tiếng Việt`, `English` hoặc `繁體中文` ở góc trên bên phải (`🌐 語言 / Language / Ngôn ngữ`). Giao diện đổi ngay không cần tải lại trang và tự ghi nhớ trong `localStorage`. Nội dung bài giảng gốc (chữ Trung, tiếng Anh, Pinyin, timestamp) không bị dịch hay chỉnh sửa.
2. **Phát âm thanh đối chiếu:**
   - Nhấn **Chọn file âm thanh** → chọn file bài giảng trên máy (ví dụ `benchmark_out\Thu_nghiem_16k.wav`).
   - Nhấn nút `▶ mm:ss – mm:ss` ở từng đoạn để nhảy tới đúng vị trí và tự dừng cuối đoạn.
   - Nhấn **Nghe lại đoạn vừa chọn** để phát lại đoạn vừa nghe.
3. **Lọc, tìm kiếm và phân trang:**
   - Dùng 6 bộ lọc: *Tất cả đoạn*, *Các đoạn thống nhất*, *Các đoạn có khác biệt*, *Thuật ngữ chuyên ngành*, *Tiếng Anh xen tiếng Trung*, *Đoạn cần xác minh*.
   - Gõ từ khóa tiếng Trung, tiếng Anh hoặc ghi chú vào ô tìm kiếm.
   - Dùng thanh phân trang (`25 / 50 / 100 / Tất cả` đoạn mỗi trang) để duyệt nhanh trên bài giảng dài.
   - Chữ tô nền vàng ở cả 3 cột là vị trí khác nhau giữa các nguồn.

---

## 3. Ý nghĩa của 5 mức đồng thuận và cách tính "Số đoạn cần kiểm tra"

| Mức đồng thuận | Ý nghĩa |
| :--- | :--- |
| **Ba nguồn thống nhất** (`all_agree`) | Sau chuẩn hóa tạm (bỏ dấu câu/khoảng trắng, OpenCC `s2t`), các nguồn cho nội dung giống nhau. |
| **Hai nguồn thống nhất, một nguồn khác** (`two_agree_one_differs`) | Có 2 nguồn trùng nhau, 1 nguồn khác. *Lưu ý: đa số không đồng nghĩa đúng tuyệt đối.* |
| **Cả ba nguồn khác nhau** (`all_differ`) | Cả 3 nguồn đều có khác biệt — cần ưu tiên nghe lại. |
| **Chỉ có một nguồn** (`single_source_only`) | Chỉ có 1 nguồn có nội dung ở đoạn này. |
| **Không đủ dữ liệu căn chỉnh** (`insufficient_alignment`) | Độ tin cậy căn chỉnh thấp (`< 35%`) hoặc không có nội dung để so sánh đáng tin cậy. |

**Cách tính số đoạn cần kiểm tra (`needs_review`):**
Một đoạn được đánh dấu `needs_review = true` nếu thuộc bất kỳ mức nào khác `all_agree`, **HOẶC** dù `all_agree` nhưng vẫn có cảnh báo kỹ thuật (ví dụ: cả 3 nguồn cùng dùng bí danh `合併欄位` thay vì tên chuẩn `合併儲存格` trong glossary, hoặc phát hiện lặp từ). Vì vậy trên bài giảng Power BI (`280` đoạn): `113` (*two_agree_one_differs*) + `28` (*all_differ*) + `1` (*insufficient_alignment*) + `1` (*all_agree* có `glossary_alias` ở đoạn #17) = **`143` đoạn cần kiểm tra**.

---

## 4. Ý nghĩa của timestamp gốc và timestamp ước tính

- **Thời gian trực tiếp từ ASR (`exact`):** Mốc thời gian lấy trực tiếp từ nguồn ASR có timestamp (ví dụ Breeze ASR). Cho phép bấm nút phát audio.
- **Thời gian ước tính (`estimated`):** Suy ra cho nguồn toàn văn không có timestamp (NotebookLM, Paraformer) khi căn chỉnh với nguồn neo đạt độ tin cậy `>= 35%`. Luôn hiển thị kèm nhãn **Thời gian ước tính** và `%` độ tin cậy.
- **Không có mốc thời gian (`none`) / Không hợp lệ (`invalid`):** Khi độ tin cậy căn chỉnh `< 35%` (ví dụ đoạn #280 `掰掰` vs `拜拜` có độ khớp ký tự `0%`) hoặc timestamp gốc âm / `end < start`, hệ thống **không tự bịa thời gian** và **không tạo nút phát giả định**.

---

## 5. Cách ghi chú và xuất kết quả xác minh

1. Ở từng đoạn, chọn **Trạng thái xác minh**: *Chưa kiểm tra* (`pending`), *AI đề xuất* (`ai_suggested`), *Đã xác minh* (`verified`), hoặc *Không đủ dữ liệu* (`insufficient_data`).
2. Điền 3 ô ghi chú: **Nội dung đã xác nhận**, **Nội dung chưa xác định**, và **Ghi chú tiếng Việt**.
3. Dữ liệu tự động lưu tạm vào `localStorage` của trình duyệt (nếu trình duyệt chặn `localStorage`, trang vẫn hoạt động bình thường và hiển thị cảnh báo nhắc xuất file).
4. Nhấn **Lưu kết quả kiểm tra (JSON)** để tải file `verification_notes_YYYY-MM-DD.json` riêng về máy mà không làm thay đổi file đối chiếu gốc.

---

## 6. Giới hạn hiện tại

- **Chưa bật gọi Gemini trực tiếp:** Đã có hàm chuẩn bị payload `prepare_gemini_review_payload` ở trạng thái tắt (chế độ so sánh văn bản cục bộ, không gửi dữ liệu lên đám mây).
- **Nhận diện đồng âm tiếng Trung ở mức heuristic:** Chưa tích hợp so sánh độ gần âm Pinyin (`pypinyin`) nên các từ đồng âm khác hoàn toàn mặt chữ (như `掰掰` và `拜拜`) sẽ có độ tin cậy căn chỉnh thấp.
- **Cấu hình OpenCC:** Đọc tự động từ `app.config` (hiện là `s2t`), không tự đổi sang `s2twp`.
