# Tiện ích dùng chung cho app học sinh (app_hs.py) và giáo viên (app_gv.py).
#
# Gồm 4 nhóm việc:
#   1. Nạp 2 model UIT-VSFC đã train sẵn (TF-IDF + Logistic Regression).
#   2. Tách phản hồi thành từng ý rồi phân loại cảm xúc / chủ đề cho từng ý.
#      Kết quả cuối = dự đoán của model + lớp luật từ khóa (xem split_opinions,
#      _find_aspect, _rule_sentiment) để câu có nhiều ý trái ngược không bị
#      ép chung một nhãn.
#   3. Đọc/ghi file phản hồi ẩn danh data/feedback.csv (mỗi ý một dòng, các ý
#      cùng một lần gửi dùng chung submission_token).
#   4. Quản lý danh sách giáo viên (data/teachers.csv) và cho phép giáo viên
#      thêm/xóa phản hồi trực tiếp trong app_gv.py.
#   5. Gọi Gemini API bằng thư viện chuẩn (urllib) để viết báo cáo ngắn cho
#      giáo viên, không cần cài thêm package ngoài requirements.txt.
#
# Quy ước theo các bài đã học: xem Buoi_7_deploy/streamlit_chat.py (bố cục app
# Streamlit, đọc key từ secrets/.env) và Buoi_9/EduFeedback/src (tách logic
# dùng chung khỏi giao diện, giữ nguyên nhãn tiếng Việt khi hiển thị).

import csv
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import html
import re
import unicodedata
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

# --- Đường dẫn và cột của file phản hồi ------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
FEEDBACK_PATH = ROOT_DIR / "data" / "feedback.csv"
TEACHERS_PATH = ROOT_DIR / "data" / "teachers.csv"
TEACHERS_COLUMNS = ["teacher_name"]
DEFAULT_TEACHER = "Giáo viên bộ môn"
UNASSIGNED_TEACHER = "Chưa phân công"
FEEDBACK_COLUMNS = [
    "submission_token",
    "opinion_index",
    "created_at",
    "feedback_text",
    "opinion_text",
    "aspect",
    "sentiment",
    "sentiment_source",
    "sentiment_confidence",
    "topic",
    "topic_source",
    "topic_confidence",
    "session_date",
    "teacher",
]

# --- Nhãn hiển thị cho model -------------------------------------------------
# Mã lớp gốc của UIT-VSFC: cảm xúc 0/1/2, chủ đề 0..3 (đúng theo cột
# sentiment_label / topic_label trong data/uit_vsfc_all.csv).
SENTIMENT_LABELS = {
    0: "Tiêu cực",
    1: "Trung tính",
    2: "Tích cực",
}
TOPIC_LABELS = {
    0: "Giảng viên",
    1: "Chương trình đào tạo",
    2: "Cơ sở vật chất",
    3: "Khác",
}

# --- Luật từ khóa theo khía cạnh --------------------------------------------
# Mỗi phần tử: (khía cạnh hiển thị, chủ đề gốc, các cụm từ khóa đã bỏ dấu).
# Thứ tự quan trọng: _find_aspect() lấy khía cạnh khớp ĐẦU TIÊN, nên các
# khía cạnh cụ thể (bài tập, lịch học, tài liệu) phải đứng trước chủ đề rộng
# "Chương trình đào tạo" nếu không muốn mọi câu đều bị gom vào nhãn rộng.
_ASPECTS = (
    (
        "Giảng viên",
        "Giảng viên",
        ("giang vien", "giao vien", "giang bai", "giang day", "cach day", "thay co"),
    ),
    (
        "Khối lượng bài tập",
        "Chương trình đào tạo",
        ("bai tap", "do an", "khoi luong", "han nop", "deadline"),
    ),
    (
        "Lịch học",
        "Chương trình đào tạo",
        ("lich hoc", "thoi khoa bieu", "gio hoc", "tiet hoc", "thoi luong"),
    ),
    (
        "Tài liệu học tập",
        "Chương trình đào tạo",
        ("giao trinh", "slide", "tai lieu", "hoc lieu", "sach"),
    ),
    (
        "Cơ sở vật chất",
        "Cơ sở vật chất",
        (
            "co so vat chat",
            "phong hoc",
            "phong thuc hanh",
            "may chieu",
            "am thanh",
            "ban ghe",
            "wifi",
            "dieu hoa",
            "thiet bi",
            "loa",
        ),
    ),
)
# Cụm từ thể hiện ý lưng chừng / trung tính, ưu tiên xét trước tiêu cực.
_NEUTRAL_CUES = (
    "tam on",
    "tam duoc",
    "binh thuong",
    "cung duoc",
    "vua phai",
    "khong tot khong xau",
)
_NEGATIVE_CUES = (
    "khong de hieu",
    "kho hieu",
    "khong hieu",
    "qua nhieu",
    "hoi nhieu",
    "nhieu bai tap",
    "bai tap nhieu",
    "khong du thoi gian",
    "khong kip",
    "thieu",
    "kem chat luong",
    "on ao",
    "khong ro",
    # Lưu ý: không dùng "te" trơ — sau khi bỏ dấu, "tệ" và "tế" trong
    # "thực tế" đều thành "te", sẽ bắt nhầm ý tích cực thành tiêu cực.
    # Chữ "tệ" có dấu được kiểm tra riêng trong _rule_sentiment.
)
_POSITIVE_CUES = (
    "de hieu",
    "rat hay",
    "giang hay",
    "nhiet tinh",
    "ro rang",
    "hieu qua",
    "hai long",
    "tich cuc",
    "thich",
    "than thien",
    "phu hop",
    "thuc te",
    "bo ich",
    "dua ra vi du",
)


# Cụm từ đánh giá tiêu cực / tích cực (đã bỏ dấu để so khớp được cả khi học
# sinh viết không dấu). Các cụm này bổ trợ model khi câu quá ngắn hoặc mới lạ.


def load_env_file(path: Path | None = None) -> None:
    """Đọc các dòng KEY=VALUE trong .env cục bộ (không ghi đè biến đã có).

    Streamlit không tự đọc file .env như python-dotenv, nên app tự nạp để
    GEMINI_API_KEY / GEMINI_MODEL đặt ở thư mục gốc vẫn dùng được. Biến môi
    trường thật trên máy (nếu đã có) được ưu tiên nhờ os.environ.setdefault.
    """
    env_path = path or (ROOT_DIR / ".env")
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def week_of_month(day) -> int:
    """Tuần thứ mấy của tháng (tuần chứa ngày 1 là tuần 1, tuần bắt đầu thứ Hai)."""
    first_weekday = date(day.year, day.month, 1).weekday()  # Thứ Hai = 0
    return (day.day - 1 + first_weekday) // 7 + 1


def month_week_label(day) -> str:
    """Ví dụ: 'Tháng 12/2026 · Tuần 2' cho ngày 12/12/2026."""
    return f"Tháng {day.month}/{day.year} · Tuần {week_of_month(day)}"


def _vn_date_iso(value) -> str:
    """Ngày (giờ VN, ISO) suy từ một mốc thời gian ISO; rỗng nếu không đọc được."""
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)[:10] if value else ""
    if moment.tzinfo is not None:
        moment = moment.astimezone(ZoneInfo("Asia/Ho_Chi_Minh"))
    return moment.date().isoformat()


def ui_sentiment_label(sentiment: str) -> str:
    """Hiển thị cảm xúc cho người đọc: 'Trung tính' được gọi là 'Chưa rõ'."""
    return "Chưa rõ" if str(sentiment) == "Trung tính" else str(sentiment)


def _tag_class(sentiment: str) -> str:
    label = ui_sentiment_label(sentiment)
    if label == "Tích cực":
        return "tag-pos"
    if label == "Tiêu cực":
        return "tag-neg"
    return "tag-unk"


def highlight_feedback_text(original: str, opinions) -> str:
    """Bao quanh mỗi ý đã tách trong câu gốc bằng thẻ màu (an toàn HTML)."""
    text = str(original)
    lower = text.lower()
    spans = []
    for opinion in opinions:
        phrase = str(opinion.get("opinion_text") or opinion.get("phrase") or "").strip()
        if len(phrase) < 4 or re.fullmatch(r"\d+[\.\)]?", phrase):
            continue
        start = text.find(phrase)
        if start == -1:
            start = lower.find(phrase.lower())
        if start == -1:
            continue
        end = start + len(phrase)
        if any(not (end <= s["start"] or start >= s["end"]) for s in spans):
            continue
        sentiment = opinion.get("sentiment", "")
        label = ui_sentiment_label(sentiment)
        cls = (
            "hl-pos"
            if label == "Tích cực"
            else "hl-neg"
            if label == "Tiêu cực"
            else "hl-unk"
        )
        spans.append({"start": start, "end": end, "cls": cls})
    spans.sort(key=lambda s: s["start"])
    out, cursor = [], 0
    for span in spans:
        out.append(html.escape(text[cursor : span["start"]]))
        out.append(
            f'<span class="hl {span["cls"]}">'
            f'{html.escape(text[span["start"] : span["end"]])}</span>'
        )
        cursor = span["end"]
    out.append(html.escape(text[cursor:]))
    return "".join(out)


def opinion_tags_html(opinions) -> str:
    """Các nhãn màu 'Khía cạnh · Cảm xúc' đặt dưới mỗi phản hồi."""
    tags = []
    for opinion in opinions:
        aspect = opinion.get("aspect") or opinion.get("topic") or "Khác"
        sentiment = opinion.get("sentiment", "")
        tags.append(
            f'<span class="tag {_tag_class(sentiment)}">'
            f"{html.escape(str(aspect))} · {html.escape(ui_sentiment_label(sentiment))}"
            "</span>"
        )
    return f'<div class="tags">{"".join(tags)}</div>'


_APP_CSS = """
<style>
:root{
  --border:#e5e7eb; --text:#111827; --muted:#6b7280;
  --pos:#15803d; --pos-bg:#dcfce7; --neg:#b91c1c; --neg-bg:#fee2e2;
  --unk:#6b7280; --unk-bg:#f3f4f6;
}
header[data-testid="stHeader"]{display:none !important;}
footer{display:none !important;}
#MainMenu{visibility:hidden;}
section[data-testid="stMain"]{background:#fafafa;}
section[data-testid="stMain"] .block-container{
  max-width:840px !important; padding:36px 20px 64px !important;
}
.app-title{font-size:22px;font-weight:600;letter-spacing:-.02em;margin:0 0 4px;color:var(--text);}
.app-meta{font-size:13px;color:var(--muted);margin:0;}
.section-title{font-size:16px;font-weight:600;margin:28px 0 6px;color:var(--text);}
.section-sub{font-size:13px;color:var(--muted);margin:0 0 14px;}
/* Hàng tổng hợp: số phản hồi | phân bổ | chủ đề */
.summary-card{
  background:#fff;border:1px solid var(--border);border-radius:12px;
  padding:18px 20px;margin:0 0 14px;display:grid;
  grid-template-columns:110px 1fr 1fr;gap:20px;align-items:start;
}
@media (max-width:640px){.summary-card{grid-template-columns:1fr;gap:16px;}}
.sum-label{font-size:12px;color:var(--muted);margin-bottom:4px;}
.sum-val{font-size:20px;font-weight:600;letter-spacing:-.01em;color:var(--text);}
.sum-val-sm{font-size:15px;font-weight:600;padding-top:4px;color:var(--text);}
.sum-sub{font-size:12px;color:var(--muted);margin-top:2px;}
.stacked-bar{display:flex;height:6px;border-radius:999px;overflow:hidden;background:#f3f4f6;margin-top:10px;gap:2px;}
.bar-pos{background:#22c55e;} .bar-neg{background:#ef4444;} .bar-unk{background:#d1d5db;}
.topic-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;}
.topic-pill{font-size:12px;padding:2px 8px;border-radius:6px;background:#f3f4f6;color:var(--text);}
/* Bảng tổng hợp 2 cột */
.summary-column-title{font-size:13px;font-weight:600;margin:0 0 8px;}
.summary-positive{color:var(--pos);}
.summary-negative{color:var(--neg);}
.st-key-gv_positive_summary,
.st-key-gv_negative_summary{
  background:#fff;border:1px solid var(--border);border-radius:12px;
  padding-bottom:30px;
}
.st-key-gv_positive_summary .summary-column-title,
.st-key-gv_negative_summary .summary-column-title{
  padding:0;background:transparent;border:0;border-radius:0;margin-bottom:12px;
}
.st-key-gv_positive_summary .sum-list,
.st-key-gv_negative_summary .sum-list{margin-bottom:0;}
.sum-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:10px;}
.sum-list li{font-size:14px;line-height:1.5;display:flex;justify-content:space-between;align-items:baseline;gap:10px;color:var(--text);}
.sum-meta{flex-shrink:0;font-size:11px;color:var(--muted);background:#f3f4f6;padding:2px 7px;border-radius:5px;}
.sum-empty{font-size:13px;color:var(--muted);}
/* Thẻ phản hồi chi tiết */
.feedback-card{background:#fff;border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin-bottom:12px;}
.card-top{display:flex;justify-content:space-between;gap:12px;font-size:12px;color:var(--muted);margin-bottom:8px;}
.card-text{font-size:15px;line-height:1.7;margin-bottom:14px;color:var(--text);}
.hl{padding:1px 4px;border-radius:4px;}
.hl-pos{background:var(--pos-bg);color:var(--pos);}
.hl-neg{background:var(--neg-bg);color:var(--neg);}
.hl-unk{border-bottom:1.5px dashed #9ca3af;}
.tags{display:flex;flex-wrap:wrap;gap:6px;}
.tag{font-size:12px;padding:3px 9px;border-radius:999px;border:1px solid transparent;}
.tag-pos{background:var(--pos-bg);color:var(--pos);}
.tag-neg{background:var(--neg-bg);color:var(--neg);}
.tag-unk{background:var(--unk-bg);color:var(--unk);border-color:var(--border);}
.hint-text{margin-top:16px;font-size:12px;color:var(--muted);text-align:center;}
.empty-box{padding:32px;text-align:center;font-size:14px;color:var(--muted);background:#fff;border:1px solid var(--border);border-radius:12px;}
/* 3 bước cho học sinh */
.steps-card{background:#fff;border:1px solid var(--border);border-radius:12px;padding:16px 20px;margin:18px 0 22px;display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;}
@media (max-width:640px){.steps-card{grid-template-columns:1fr;gap:10px;}}
.step-num{display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:999px;background:var(--text);color:#fff;font-size:12px;font-weight:600;margin-bottom:6px;}
.step-title{font-size:13px;font-weight:600;color:var(--text);}
.step-desc{font-size:12px;color:var(--muted);margin-top:2px;line-height:1.5;}
/* Widget Streamlit: tab, nút, ô nhập */
.stTabs [data-baseweb="tab-list"]{gap:20px;border-bottom:1px solid var(--border);margin-bottom:20px;}
.stTabs [data-baseweb="tab"]{font-size:14px;font-weight:500;color:var(--muted);padding:10px 2px;}
.stTabs [aria-selected="true"]{color:var(--text);font-weight:600;}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button{
  border-radius:8px !important;border:1px solid var(--border) !important;
  background:#fff !important;color:var(--text) !important;
  font-size:13px !important;font-weight:500 !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"]{
  background:var(--text) !important;border-color:var(--text) !important;color:#fff !important;
}
[data-testid="stSegmentedControl"] button[aria-pressed="true"]{
  background:var(--text) !important;color:#fff !important;
}
[data-baseweb="select"] > div, textarea{border-radius:8px !important;background:#fff !important;}
[data-testid="stWidgetLabel"] p{font-size:13px;color:var(--muted);}
div[data-testid="stExpander"]{border:1px solid var(--border);border-radius:12px;background:#fff;margin-bottom:10px;}
[data-testid="stDialog"] > div:first-child{background:#fff;border-radius:12px;}
[data-testid="stAlert"]{border-radius:12px;}
[data-testid="stCaptionContainer"] p{color:var(--muted);font-size:12px;}
hr{border-color:var(--border);}
</style>
"""


def apply_app_styles() -> None:
    """Áp giao diện sáng, gọn (nền #fafafa, thẻ trắng bo 12px) cho cả hai app.

    Import streamlit ở trong hàm để app_utils vẫn dùng được trong unit test
    mà không cần khởi động Streamlit.
    """
    import streamlit as st

    st.markdown(_APP_CSS, unsafe_allow_html=True)


def load_models() -> dict:
    """Nạp 2 model đã lưu trong models/, báo lỗi rõ nếu còn thiếu file."""
    paths = {
        "sentiment": MODEL_DIR / "sentiment_model.joblib",
        "topic": MODEL_DIR / "topic_model.joblib",
    }
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Thiếu model: "
            + ", ".join(missing)
            + ". Hãy giải nén hai file model vào thư mục models/."
        )
    return {name: joblib.load(path) for name, path in paths.items()}


def _top_probabilities(model, text: str, labels: dict[int, str]) -> list[dict]:
    """Xếp hạng xác suất các lớp của một model cho một câu, cao nhất trước."""
    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_
    # classes_ có thể không theo thứ tự 0,1,2 nên ghép với classes_ trước khi
    # đổi sang nhãn chữ; không giả định vị trí mảng là mã lớp.
    ranked = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {
            "label": labels[int(class_id)],
            "confidence": float(probability),
        }
        for class_id, probability in ranked
    ]


def predict_feedback(text: str, models: dict) -> dict:
    """Dự đoán cảm xúc và chủ đề cho một câu / một ý đã tách.

    Trả về nhãn đứng đầu kèm độ tin cậy và toàn bộ danh sách xếp hạng để
    giao diện hiển thị các lựa chọn thay thế.
    """
    sentiment = _top_probabilities(
        models["sentiment"], text, SENTIMENT_LABELS
    )
    topic = _top_probabilities(models["topic"], text, TOPIC_LABELS)
    return {
        "sentiment": sentiment[0]["label"],
        "sentiment_confidence": sentiment[0]["confidence"],
        "sentiment_alternatives": sentiment,
        "topic": topic[0]["label"],
        "topic_confidence": topic[0]["confidence"],
        "topic_alternatives": topic,
    }


# --- Chuẩn hóa văn bản và luật từ khóa --------------------------------------
def _normalized_text(text: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt, đổi 'đ' -> 'd', gom khoảng trắng.

    Đổi 'gv' -> 'giang vien' trước khi bỏ dấu để từ viết tắt phổ biến của học
    sinh khớp được với từ khóa khía cạnh 'giang vien'.
    """
    text = re.sub(r"(?<!\w)gv(?!\w)", "giang vien", text.lower())
    decomposed = unicodedata.normalize("NFD", text)
    plain = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    return re.sub(r"\s+", " ", plain.replace("đ", "d")).strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    """So khớp nguyên cụm từ theo ranh giới chữ/số (tránh 'te' trong 'test')."""
    return bool(
        re.search(
            rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
            text,
        )
    )


def _find_aspect(text: str) -> dict | None:
    """Tìm khía cạnh đầu tiên khớp từ khóa; không khớp thì trả None."""
    plain = _normalized_text(text)
    for aspect, topic, cues in _ASPECTS:
        if any(_contains_phrase(plain, cue) for cue in cues):
            return {"aspect": aspect, "topic": topic}
    return None


def _rule_sentiment(text: str) -> str | None:
    """Đoán cảm xúc bằng từ khóa; trả None nếu không đủ căn cứ để ghi đè model.

    Thứ tự xét: trung tính -> tiêu cực -> tích cực. Cụm trung tính như
    "cũng tạm" phải xét trước để không bị "tạm" hay từ khác kéo về tiêu cực.
    """
    plain = _normalized_text(text)
    if any(_contains_phrase(plain, cue) for cue in _NEUTRAL_CUES):
        return "Trung tính"
    # "tệ" phải kiểm tra trên chữ có dấu: bỏ dấu sẽ lẫn với "tế" (thực tế).
    if re.search(r"(?<!\w)tệ(?!\w)", str(text).lower()):
        return "Tiêu cực"
    if any(_contains_phrase(plain, cue) for cue in _NEGATIVE_CUES):
        return "Tiêu cực"
    if any(_contains_phrase(plain, cue) for cue in _POSITIVE_CUES):
        return "Tích cực"
    return None


# --- Tách ý và phân loại từng ý ---------------------------------------------
def split_opinions(text: str) -> list[str]:
    """Tách phản hồi hỗn hợp tại từ nối tương phản và dấu phẩy mở chủ đề mới.

    Ví dụ: "Giáo viên giảng dễ hiểu nhưng bài tập hơi nhiều." được tách thành
    2 ý để mỗi ý có cảm xúc / khía cạnh riêng thay vì ép cả câu vào một nhãn.
    Dấu phẩy chỉ tách khi mảnh sau mở một khía cạnh mới hoặc đổi cảm xúc rõ
    ràng; các mảnh phụ khác được gộp lại cho đủ ngữ cảnh.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    # 1. Tách câu theo dấu kết thúc câu / xuống dòng.
    sentence_parts = re.split(r"[.!?;\n]+", text.strip())
    opinions = []
    for sentence in sentence_parts:
        # 2. Tách tiếp tại các từ nối tương phản trong cùng câu.
        contrast_parts = re.split(
            r"\b(?:tuy\s+nhiên|nhưng(?:\s+mà)?|song)\b",
            sentence,
            flags=re.IGNORECASE,
        )
        for contrast_part in contrast_parts:
            # 3. Xét từng mảnh ngăn bởi dấu phẩy: giữ lại nếu là ý mới.
            fragments = [part.strip(" ,") for part in contrast_part.split(",")]
            fragments = [part for part in fragments if part]
            merged = []
            for fragment in fragments:
                if not merged:
                    merged.append(fragment)
                    continue

                previous = merged[-1]
                previous_aspect = _find_aspect(previous)
                fragment_aspect = _find_aspect(fragment)
                previous_sentiment = _rule_sentiment(previous)
                fragment_sentiment = _rule_sentiment(fragment)
                new_aspect = (
                    fragment_aspect is not None
                    and (
                        previous_aspect is None
                        or fragment_aspect["aspect"] != previous_aspect["aspect"]
                    )
                )
                changed_sentiment = (
                    previous_sentiment is not None
                    and fragment_sentiment is not None
                    and previous_sentiment != fragment_sentiment
                )
                if new_aspect or changed_sentiment:
                    merged.append(fragment)
                else:
                    merged[-1] = f"{previous}, {fragment}"
            opinions.extend(merged)

    return opinions


def predict_opinions(text: str, models: dict) -> list[dict]:
    """Tách phản hồi thành từng ý rồi phân loại cảm xúc + khía cạnh mỗi ý.

    Mỗi ý đi qua model UIT-VSFC trước; sau đó luật từ khóa được ưu tiên hơn
    nếu khớp (sentiment_source / topic_source ghi rõ nguồn là "Cụm từ đánh
    giá"/"Từ khóa chủ đề" hay "Mô hình") để giao diện giải thích minh bạch.
    """
    clauses = split_opinions(text)
    if not clauses:
        raise ValueError("Không tìm thấy nội dung ý kiến để phân loại.")

    opinions = []
    for index, clause in enumerate(clauses, start=1):
        prediction = predict_feedback(clause, models)
        aspect_match = _find_aspect(clause)
        rule_sentiment = _rule_sentiment(clause)

        # Luật từ khóa thắng nếu khớp; không khớp thì lấy nhãn model dự đoán.
        sentiment = rule_sentiment or prediction["sentiment"]
        topic = (
            aspect_match["topic"] if aspect_match else prediction["topic"]
        )
        # Lấy lại đúng độ tin cậy của nhãn được chọn (kể cả khi luật ghi đè).
        sentiment_score = next(
            item["confidence"]
            for item in prediction["sentiment_alternatives"]
            if item["label"] == sentiment
        )
        topic_score = next(
            item["confidence"]
            for item in prediction["topic_alternatives"]
            if item["label"] == topic
        )
        opinions.append(
            {
                "opinion_index": index,
                "opinion_text": clause,
                "aspect": (
                    aspect_match["aspect"] if aspect_match else topic
                ),
                "sentiment": sentiment,
                "sentiment_source": (
                    "Cụm từ đánh giá" if rule_sentiment else "Mô hình"
                ),
                "sentiment_confidence": sentiment_score,
                "topic": topic,
                "topic_source": (
                    "Từ khóa chủ đề" if aspect_match else "Mô hình"
                ),
                "topic_confidence": topic_score,
                "sentiment_alternatives": prediction["sentiment_alternatives"],
                "topic_alternatives": prediction["topic_alternatives"],
            }
        )
    return opinions


def predict_many(texts, models: dict) -> pd.DataFrame:
    """Dự đoán cảm xúc và chủ đề cho một loạt câu (dùng cho kiểm thử/model)."""
    clean_texts = [str(text).strip() for text in texts]
    if not clean_texts or any(not text for text in clean_texts):
        raise ValueError("Danh sách phản hồi phải có văn bản và không có dòng rỗng.")

    output = pd.DataFrame({"text": clean_texts})
    for task, label_map in (
        ("sentiment", SENTIMENT_LABELS),
        ("topic", TOPIC_LABELS),
    ):
        model = models[task]
        probabilities = model.predict_proba(clean_texts)
        classes = model.named_steps["classifier"].classes_
        best_indexes = probabilities.argmax(axis=1)
        predicted_ids = classes[best_indexes]
        output[task] = [label_map[int(class_id)] for class_id in predicted_ids]
        output[f"{task}_confidence"] = probabilities.max(axis=1)
    return output


# --- Gọi Gemini viết báo cáo -------------------------------------------------
# Theo mẫu Buoi_7_deploy/streamlit_chat.py: app chỉ gửi số liệu + trích dẫn
# phản hồi mà giáo viên đang lọc được, không gửi thông tin định danh nào.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

REPORT_SYSTEM_PROMPT = """Bạn viết một báo cáo ngắn bằng tiếng Việt dễ hiểu cho giáo viên đọc.

Cấu trúc bắt buộc (dùng đúng các tiêu đề markdown này):
## Tóm tắt nhanh
## Điểm tốt cần giữ
## Điểm cần cải thiện
## Đề xuất cho buổi học tới
## Kết luận

Quy tắc viết:
- Chỉ dùng số liệu và câu phản hồi được cung cấp trong prompt. Không bịa thêm
  con số, phản hồi hoặc nhận định ngoài dữ liệu; số liệu phải chính xác.
- Tất cả 5 mục phải dùng cùng kiểu danh sách gạch đầu dòng bắt đầu bằng dấu -,
  không viết đoạn văn dài.
- "Tóm tắt nhanh": 2-4 bullet, mỗi bullet một ý ngắn; chỉ giữ số liệu khi cần.
- "Đề xuất cho buổi học tới": 3-5 bullet, mỗi bullet một việc cụ thể, gắn với
  điểm cần cải thiện.
- "Điểm tốt cần giữ", "Điểm cần cải thiện" và "Kết luận": viết khách quan,
  mỗi mục tối đa 3 bullet; mỗi bullet chỉ một ý và một câu ngắn.
- Không lặp lại số lượng, tỷ lệ phần trăm hoặc giải thích nguyên nhân dài.
  Chỉ giữ số liệu khi thật sự cần để làm rõ kết luận.
- Nếu cần dẫn chứng, chỉ trích một cụm ngắn đúng nguyên văn trong dấu “ ”;
  không thêm bình luận dài sau trích dẫn.
- "Kết luận": 1-2 bullet, nêu kết luận chung và điểm cần theo dõi.
- Nếu dữ liệu quá ít để kết luận, ghi rõ "Chưa đủ dữ liệu để kết luận".
- Không dùng trích dẫn học thuật, không thêm mục tài liệu tham khảo.
- Toàn bộ báo cáo khoảng 350-550 từ.
"""


def split_report_sections(text: str) -> list[tuple[str, str]]:
    """Tách báo cáo Markdown thành các mục để hiển thị thành thẻ riêng."""
    matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", text))
    if not matches:
        return [("Báo cáo", text.strip())] if text.strip() else []

    sections = []
    prefix = text[: matches[0].start()].strip()
    if prefix:
        sections.append(("Báo cáo", prefix))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        sections.append((match.group(1).strip(), body))
    return sections


def generate_report_text(
    api_key: str, model: str, prompt: str, *, timeout: int = 90
) -> str:
    """Gọi Gemini API (REST, thư viện chuẩn) và trả nội dung báo cáo dạng text."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Chưa có Gemini API key.")
    model_name = (model or "").strip() or DEFAULT_GEMINI_MODEL
    # Gọi REST trực tiếp bằng urllib để không cần cài google-genai.
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": REPORT_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 2048},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        message = raw[:300]
        try:
            message = json.loads(raw)["error"]["message"] or message
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f"Gemini trả lỗi {error.code}: {message}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            "Không kết nối được tới Gemini (có thể do mạng). "
            "Hãy kiểm tra Internet rồi thử lại."
        ) from error

    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as error:
        feedback = data.get("promptFeedback") or {}
        reason = feedback.get("blockReason", "")
        detail = f" (lý do: {reason})" if reason else ""
        raise RuntimeError(
            f"Gemini không trả được báo cáo{detail}. Hãy thử tạo lại."
        ) from error
    if not text or not text.strip():
        raise RuntimeError("Gemini trả về báo cáo rỗng. Hãy thử tạo lại.")
    return text.strip()


# --- Quản lý danh sách giáo viên --------------------------------------------
def load_teachers() -> list[str]:
    """Đọc tên giáo viên trong data/teachers.csv; file chưa có thì có 1 GV mặc định.

    File tồn tại nhưng chỉ có dòng tiêu đề nghĩa là giáo viên đã xóá hết,
    khi đó trả về [] để app học sinh biết chưa có giáo viên nào.
    """
    if not TEACHERS_PATH.is_file() or TEACHERS_PATH.stat().st_size == 0:
        return [DEFAULT_TEACHER]
    try:
        with TEACHERS_PATH.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "teacher_name" not in reader.fieldnames:
                return []
            teachers = []
            seen = set()
            for row in reader:
                name = " ".join(str(row.get("teacher_name") or "").split())
                if name and name.casefold() not in seen:
                    seen.add(name.casefold())
                    teachers.append(name)
            return teachers
    except OSError:
        return [DEFAULT_TEACHER]


def _write_teachers(teachers: list[str]) -> None:
    """Ghi lại toàn bộ danh sách giáo viên (dùng file tạm rồi thay thế)."""
    TEACHERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = TEACHERS_PATH.with_name(TEACHERS_PATH.name + ".tmp")
    with temp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEACHERS_COLUMNS)
        writer.writeheader()
        for name in teachers:
            writer.writerow({"teacher_name": name})
    os.replace(temp_path, TEACHERS_PATH)


def add_teacher(name: str) -> str:
    """Thêm giáo viên mới; báo lỗi rõ nếu rỗng, quá dài hoặc trùng tên."""
    clean_name = " ".join(str(name or "").split())
    if not clean_name:
        raise ValueError("Tên giáo viên không được để trống.")
    if len(clean_name) > 80:
        raise ValueError("Tên giáo viên tối đa 80 ký tự.")
    teachers = load_teachers()
    if any(clean_name.casefold() == item.casefold() for item in teachers):
        raise ValueError(f"Giáo viên '{clean_name}' đã có trong danh sách.")
    teachers.append(clean_name)
    _write_teachers(teachers)
    return clean_name


def remove_teacher(name: str) -> bool:
    """Bớt giáo viên khỏi danh sách; phản hồi cũ của GV vẫn được giữ nguyên."""
    teachers = load_teachers()
    remaining = [item for item in teachers if item != name]
    if len(remaining) == len(teachers):
        return False
    _write_teachers(remaining)
    return True


# --- Lưu trữ phản hồi ẩn danh trong CSV local --------------------------------
def _write_feedback_rows(rows: list[dict]) -> None:
    """Ghi lại CSV phản hồi qua file tạm (có BOM để Excel đọc đúng tiếng Việt)."""
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = FEEDBACK_PATH.with_name(FEEDBACK_PATH.name + ".tmp")
    with temp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FEEDBACK_COLUMNS,
            extrasaction="ignore",
            restval="",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp_path, FEEDBACK_PATH)


def _migrate_feedback_csv() -> None:
    """Thêm cột session_date / teacher vào CSV cũ nếu còn thiếu.

    CSV cũ chưa có ngày học hoặc chưa gắn giáo viên thì suy ngày gửi (giờ VN)
    và để trống tên GV (hiển thị là 'Chưa phân công') để không mất dữ liệu cũ.
    """
    with FEEDBACK_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return
        missing = set(FEEDBACK_COLUMNS) - set(reader.fieldnames)
        if not missing:
            return
        rows = list(reader)
    for row in rows:
        if "session_date" in missing:
            row["session_date"] = _vn_date_iso(row.get("created_at", ""))
        if "teacher" in missing:
            row["teacher"] = ""
    _write_feedback_rows(rows)


def save_feedback(
    submission_token: str,
    text: str,
    opinions: list[dict],
    session_date: str | None = None,
    teacher: str | None = None,
) -> None:
    """Lưu mọi ý của một lần gửi ẩn danh, mỗi submission_token chỉ ghi một lần.

    Mỗi ý là một dòng để giáo viên lọc/thống kê theo ý; cột feedback_text giữ
    nguyên câu gốc để đối chiếu. Dùng append để không đọc lại toàn bộ file
    khi ghi; nếu token đã có trong CSV thì bỏ qua (chống gửi trùng).
    """
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if FEEDBACK_PATH.is_file() and FEEDBACK_PATH.stat().st_size:
        _migrate_feedback_csv()
        existing_tokens = set(
            pd.read_csv(FEEDBACK_PATH, usecols=["submission_token"])[
                "submission_token"
            ].astype(str)
        )
        if submission_token in existing_tokens:
            return

    # Giờ lưu theo UTC; ngày học (session_date) là ngày học sinh chọn, thiếu
    # thì suy từ thời điểm gửi theo giờ Việt Nam.
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    session_date = session_date or _vn_date_iso(created_at)
    teacher = " ".join(str(teacher or "").split())
    records = [
        {
            "submission_token": submission_token,
            "opinion_index": opinion["opinion_index"],
            "created_at": created_at,
            "feedback_text": text.strip(),
            "opinion_text": opinion["opinion_text"],
            "aspect": opinion["aspect"],
            "sentiment": opinion["sentiment"],
            "sentiment_source": opinion["sentiment_source"],
            "sentiment_confidence": opinion["sentiment_confidence"],
            "topic": opinion["topic"],
            "topic_source": opinion["topic_source"],
            "topic_confidence": opinion["topic_confidence"],
            "session_date": session_date,
            "teacher": teacher,
        }
        for opinion in opinions
    ]
    # File mới dùng UTF-8 có BOM để Excel mở đúng tiếng Việt; ghi nối thì
    # giữ nguyên encoding hiện tại của file.
    write_header = not FEEDBACK_PATH.exists() or FEEDBACK_PATH.stat().st_size == 0
    encoding = "utf-8-sig" if write_header else "utf-8"
    with FEEDBACK_PATH.open("a", encoding=encoding, newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FEEDBACK_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(records)


def delete_feedback(submission_token: str) -> int:
    """Xóa toàn bộ các ý thuộc một lần gửi; trả về số dòng đã xóa."""
    if not FEEDBACK_PATH.is_file() or FEEDBACK_PATH.stat().st_size == 0:
        return 0
    _migrate_feedback_csv()
    frame = pd.read_csv(FEEDBACK_PATH, encoding="utf-8-sig")
    mask = frame["submission_token"].astype(str) == str(submission_token)
    removed = int(mask.sum())
    if not removed:
        return 0
    remaining = frame.loc[~mask, FEEDBACK_COLUMNS]
    remaining = remaining.astype(object).where(remaining.notna(), "")
    _write_feedback_rows(remaining.to_dict("records"))
    return removed


def load_feedback() -> pd.DataFrame:
    """Đọc CSV phản hồi local, mới nhất trước; trả DataFrame rỗng nếu chưa có."""
    if not FEEDBACK_PATH.is_file() or FEEDBACK_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)
    feedback = pd.read_csv(FEEDBACK_PATH, encoding="utf-8-sig")
    missing = set(FEEDBACK_COLUMNS) - set(feedback.columns)
    if missing - {"session_date", "teacher"}:
        raise ValueError(f"CSV phản hồi thiếu cột: {sorted(missing)}")
    if "session_date" in missing:  # CSV cũ: ngày buổi học = ngày gửi (giờ VN)
        feedback["session_date"] = feedback["created_at"].map(_vn_date_iso)
    if "teacher" in missing:  # CSV cũ chưa có giáo viên nhận xét
        feedback["teacher"] = ""
    feedback["teacher"] = (
        feedback["teacher"].astype(object).where(feedback["teacher"].notna(), "").astype(str)
    )
    # Sắp xếp mới nhất trước; trong cùng lần gửi thì theo thứ tự ý ban đầu.
    feedback = feedback[FEEDBACK_COLUMNS]
    return feedback.sort_values(
        ["created_at", "opinion_index"],
        ascending=[False, True],
    ).reset_index(drop=True)
