---
name: test_web
description: Kiểm thử tự động toàn diện giao diện Web StudyMate (nạp file PDF/PPTX/Audio, bấm nút, kiểm tra 3 ngôn ngữ, bắt lỗi API/Console) và tự sửa lỗi theo chế độ tiết kiệm token tối đa.
---

# Quy trình Kiểm thử & Tự Sửa Lỗi Tiết Kiệm Token (`test_web`)

## 1. Quy tắc tiết kiệm token & an toàn bắt buộc
- **Không dùng Browser Snapshot / Chụp ảnh màn hình:** Luôn kiểm thử qua script Python Playwright headless (`scripts/e2e_smoke.py`) để chỉ nhận log ngắn gọn (`PASS` hoặc dòng báo lỗi cụ thể).
- **Không đọc toàn bộ file lớn:** Khi sửa `app/static/index.html` hay file backend, chỉ dùng tìm kiếm từ khóa/selector và đọc **±30 dòng** quanh vị trí lỗi.
- **Chạy lại cục bộ:** Sau khi sửa 1 lỗi, chỉ chạy lại đúng test case đó (`--only <case>`), không chạy lại toàn bộ từ đầu cho đến bước xác nhận cuối.
- **Giới hạn vòng lặp:** Tối đa **2 lần tự sửa** cho cùng một lỗi. Nếu vẫn lỗi, dừng lại và báo cáo ngắn gọn cho người dùng.
- **Bảo vệ VRAM (GTX 1650 4GB) & Bảo mật:** Kiểm tra cổng `8000` trước; KHÔNG chạy song song 2 server FastAPI (`Breeze-ASR-25` sẽ tràn VRAM). Tuyệt đối KHÔNG đọc `.env`, `data/studymate.db`, `benchmark_out/`, `results/`.

## 2. Duy trì script tái sử dụng (`scripts/e2e_smoke.py`)
Nếu chưa có `scripts/e2e_smoke.py`, hãy viết 1 lần duy nhất script này (hỗ trợ tham số `--only <tên_test>` và `--file <đường_dẫn_slide>`) để kiểm tra các ca sau và in ra JSON tóm tắt ngắn gọn:
1. `i18n`: Chuyển lần lượt `vi` / `en` / `zh-TW`, kiểm tra không xuất hiện `undefined`, `null`, `NaN` hay nút bị ẩn/lỗi layout.
2. `slide_upload`: Nạp file `.pdf` và `.pptx` (tự tạo file mẫu tạm trong `tmp_e2e/` nếu không truyền `--file`), xác nhận `POST /slides/parse` trả `200`, hiển thị đúng số trang & từ khóa; thử nạp file `.txt` sai định dạng để kiểm tra thông báo lỗi thân thiện.
3. `enhance`: Chạy hậu kỳ 3 lớp (`POST /enhance`) kèm `slide_keywords`, kiểm tra không lỗi `500` hay lỗi JS.
4. `ask_citation`: Gửi câu hỏi (`POST /ask`), kiểm tra hiển thị thẻ `[Slide N]` và `[MM:SS]`, thao tác hover/click vào `[Slide N]` xác nhận khung xem nhanh hoạt động.
5. `summarize_history`: Chạy `/summarize`, tải lại trang (`F5`), mở lại bài giảng từ lịch sử SQLite kiểm tra khôi phục `has_slides`, sau đó gọi `DELETE /lectures/{id}` để dọn sạch dữ liệu test.
6. `console_net`: Ghi nhận mọi `console.error`, `pageerror` hoặc HTTP `500`/`422`.

## 3. Quy trình thực thi khi được gọi
1. Kiểm tra `http://127.0.0.1:8000`; nếu chưa bật thì khởi chạy tạm bằng `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
2. Chạy `.\.venv\Scripts\python.exe scripts/e2e_smoke.py`.
3. Nếu có mục `FAIL`: đọc đúng vùng code liên quan (±30 dòng), sửa lỗi, chạy lại `--only <mục_lỗi>` (tối đa 2 lần).
4. Chạy lại `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (đảm bảo giữ vững `38/38 PASS` trở lên).
5. Xóa thư mục tạm `tmp_e2e/`, tắt server tạm (nếu tự bật), cập nhật mục 3 trong `PROJECT_MEMORY.md`.
