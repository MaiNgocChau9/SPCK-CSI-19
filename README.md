# SPCK-CSI-19

**Slide:** [Canva](https://canva.link/isnumjd3oumt4zj)

[![Poster SPCK-CSI-19](docs/poster.png)](https://canva.link/isnumjd3oumt4zj)

<details>
<summary>Thông tin chi tiết</summary>

## Thành phần

- `app_hs.py`: học sinh chọn ngày học, chọn giáo viên nhận xét, nhập phản hồi
  và gửi ẩn danh.
- `app_gv.py`: giáo viên lọc theo Tháng/Tuần/Buổi/Giáo viên, xem thống kê,
  tải CSV, tạo báo cáo Gemini; thêm/xóa phản hồi và thêm/bớt giáo viên ở tab
  **Quản lý**.
- `app_utils.py`: nạp model, tách ý/phân loại, quản lý giáo viên và lưu/đọc CSV.
- `models/`: đã có sẵn `sentiment_model.joblib`, `topic_model.joblib`.
- `data/feedback.csv`: phản hồi ẩn danh (mỗi ý một dòng, giữ câu gốc).
- `data/teachers.csv`: danh sách giáo viên; chưa có file thì mặc định
  `Giáo viên bộ môn`.

## Cài đặt và chạy

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

streamlit run app.py
```

Một app duy nhất, thanh điều hướng phía trên để chuyển giữa **Học sinh** và
**Giáo viên** (có thể mở thẳng `/hoc-sinh` hoặc `/giao-vien`).

Chạy kiểm thử:

```powershell
python -m unittest discover -s tests -v
```

## Gemini

Tab **Báo cáo** dùng Gemini để viết báo cáo từ đúng số liệu và phản hồi của
bộ lọc hiện tại. Tạo file `.env` từ `.env.example` rồi điền key (không commit
`.env`):

```dotenv
GEMINI_API_KEY=<key của bạn>
GEMINI_MODEL=gemini-3.5-flash-lite
```

Cũng có thể nhập key trực tiếp trong tab **Báo cáo** (chỉ dùng trong phiên).

## Lưu ý

- Hai app chạy local trên cùng máy/thư mục để dùng chung file CSV. Không đưa
  app public khi chưa có đăng nhập và bảo vệ dữ liệu.
- Phản hồi cũ chưa gắn giáo viên hiển thị là `Chưa phân công`; xóa giáo viên
  không xóa phản hồi cũ.
- Nhãn cảm xúc/chủ đề và báo cáo Gemini chỉ hỗ trợ tổng hợp; giáo viên nên đọc
  lại phản hồi gốc trước khi kết luận.

</details>
