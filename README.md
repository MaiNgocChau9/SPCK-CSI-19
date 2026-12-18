# SPCK-CSI-19

Ứng dụng Streamlit gồm hai giao diện riêng, dùng cặp model UIT-VSFC đã huấn
luyện: phân loại cảm xúc (3 lớp) và chủ đề (4 lớp).

## Cấu trúc ứng dụng

- `app_hs.py`: học sinh nhập, xem phân loại cho từng ý và chủ động gửi phản hồi ẩn danh.
- `app_gv.py`: giáo viên xem thống kê theo ý, lọc và tải CSV phản hồi.
- `app_utils.py`: nạp model, dự đoán và lưu/đọc CSV dùng chung.

Không thu tên học sinh. Phản hồi chỉ được lưu sau khi học sinh nhấn gửi; dữ
liệu nằm tại `data/feedback.csv` trên máy chạy ứng dụng. Hai app cần chạy trên
cùng máy và cùng thư mục dự án để dùng chung file CSV. Mỗi ý được tách thành
một dòng riêng; các dòng cùng một lần gửi dùng chung mã nội bộ và giữ nguyên
câu phản hồi gốc để giáo viên đối chiếu. Có thể mở file này bằng Excel. Không đưa dữ
liệu cá nhân hoặc phản hồi nhạy cảm vào app public khi chưa có đăng nhập và
chính sách bảo vệ phù hợp.

## Cài đặt model và chạy

Giải nén `models/uit_vsfc_two_models.zip`, sau đó đặt hai file này vào `models/`:

```text
sentiment_model.joblib
topic_model.joblib
```

Tạo môi trường và cài dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`scikit-learn==1.6.1` được ghim theo phiên bản đã lưu model bằng joblib.

Mở hai terminal, đều ở thư mục gốc `SPCK-CSI-19`:

```powershell
streamlit run app_hs.py
```

```powershell
streamlit run app_gv.py --server.port 8502
```

Terminal thứ nhất mở giao diện học sinh; terminal thứ hai mở giao diện giáo
viên. Phản hồi mới sẽ hiện trong dashboard sau khi tải lại trang hoặc tương tác
với app. Có thể chạy kiểm thử logic dùng chung bằng:

```powershell
python -m unittest discover -s tests -v
```

## Báo cáo bằng Gemini (tab Báo cáo bên giáo viên)

Tab **Báo cáo** trong `app_gv.py` dùng Gemini API để viết một báo cáo ngắn,
dễ hiểu (tóm tắt số liệu → điểm tốt kèm dẫn chứng → điểm cần cải thiện → đề
xuất) từ đúng số liệu và phản hồi của bộ lọc Tháng/Tuần/Buổi đang chọn. Báo cáo
hiện ngay trong tab và tải xuống được dạng `.md` (chuyển sang Word/PDF chuẩn
A4 bằng skill `bao-cao-hoc-tap` nếu cần nộp bản in). App gọi Gemini bằng thư
viện chuẩn của Python nên không cần cài thêm package.

Đặt API key theo một trong ba cách (ưu tiên theo thứ tự này): biến trong file
`.streamlit/secrets.toml` (đã có sẵn trong `.gitignore`, không commit):

```toml
GEMINI_API_KEY = "<key của bạn>"
# GEMINI_MODEL = "gemini-2.0-flash"  # tùy chọn
```

biến môi trường `GEMINI_API_KEY` trên máy chạy app; hoặc nhập trực tiếp vào ô
mật khẩu trong tab Báo cáo (chỉ dùng trong phiên đó). Lấy key miễn phí tại
Google AI Studio, mục API keys. Giáo viên nên đọc lại báo cáo trước khi dùng:
Gemini chỉ được phép dùng đúng số liệu/dẫn chứng app cung cấp, nhưng văn xuôi
vẫn có thể diễn đạt chưa chuẩn.

## Kế hoạch thực hiện (4 tuần)

| Tuần | Việc chính | Sản phẩm sau tuần |
|---|---|---|
| 1 | Chốt phạm vi bài; chuẩn bị dữ liệu/model UIT-VSFC; viết logic tách ý, phân loại cảm xúc/chủ đề | Pipeline dự đoán chạy được + test cơ bản |
| 2 | Làm app học sinh: nhập phản hồi, chọn ngày học, xem kết quả nhận diện, gửi ẩn danh vào CSV | Học sinh gửi được phản hồi hoàn chỉnh |
| 3 | Làm app giáo viên: tab Tổng hợp/Chi tiết, lọc theo tháng-tuần-buổi-chủ đề, tải CSV; thêm tab Báo cáo bằng Gemini | Giáo viên xem, lọc và tạo báo cáo được |
| 4 | Kiểm thử với dữ liệu thật, sửa lỗi phân loại; viết README/hướng dẫn; chạy thử với lớp; hoàn thiện báo cáo nộp và slide demo | Bản bàn giao: 2 app + báo cáo + demo trơn tru |

## Lưu ý về phân loại

Ứng dụng tách câu theo dấu câu, từ nối tương phản và một số thay đổi về khía
cạnh/cảm xúc. Cụm từ đánh giá và từ khóa khía cạnh được áp dụng theo luật rõ
ràng; phần còn lại do model UIT-VSFC dự đoán. Luật hiện có thể nhận diện một
số khía cạnh như giảng viên, bài tập, lịch học, tài liệu và cơ sở vật chất.
Đây là hỗ trợ theo từ khóa, không phải khả năng hiểu mọi cách diễn đạt.

UIT-VSFC có 3 nhãn cảm xúc và 4 nhãn chủ đề gốc. `Chương trình đào tạo` vẫn
là một nhãn gộp; các khía cạnh chi tiết được ghi riêng để dễ đọc, không phải
nhãn đã được huấn luyện trực tiếp từ dataset. Điểm xác suất là mức tự tin tương
đối, không phải xác nhận chắc chắn. Giáo viên nên xem câu gốc trước khi kết luận.