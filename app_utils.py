"""Shared model inference and local anonymous-feedback CSV for both apps."""

import csv
from datetime import date, datetime, timezone
import json
from pathlib import Path
import html
import re
import unicodedata
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
FEEDBACK_PATH = ROOT_DIR / "data" / "feedback.csv"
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
]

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
.summary-table-wrap{background:#fff;border:1px solid var(--border);border-radius:12px;overflow:hidden;}
.summary-table{width:100%;border-collapse:collapse;table-layout:fixed;}
.summary-table th{text-align:left;font-size:13px;font-weight:600;padding:12px 18px;background:#f9fafb;border-bottom:1px solid var(--border);}
.summary-table th:first-child{color:var(--pos);border-right:1px solid var(--border);}
.summary-table th:last-child{color:var(--neg);}
.summary-table td{vertical-align:top;padding:14px 18px;}
.summary-table td:first-child{border-right:1px solid var(--border);}
@media (max-width:640px){
  .summary-table,.summary-table tbody,.summary-table tr,.summary-table td,.summary-table th{display:block;width:100%;}
  .summary-table thead{display:none;}
  .summary-table td:first-child{border-right:none;border-bottom:1px solid var(--border);}
  .summary-table td::before{content:attr(data-label);display:block;font-size:13px;font-weight:600;margin-bottom:10px;}
  .summary-table td:first-child::before{color:var(--pos);}
  .summary-table td:last-child::before{color:var(--neg);}
}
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
    """Áp giao diện sáng, gọn (nền #fafafa, thẻ trắng bo 12px) cho cả hai app."""
    import streamlit as st

    st.markdown(_APP_CSS, unsafe_allow_html=True)


def load_models() -> dict:
    """Load both models or fail clearly when the downloaded artifacts are absent."""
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
    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_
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
    """Return labels, confidence and alternatives for one feedback sentence."""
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


def _normalized_text(text: str) -> str:
    text = re.sub(r"(?<!\w)gv(?!\w)", "giang vien", text.lower())
    decomposed = unicodedata.normalize("NFD", text)
    plain = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    return re.sub(r"\s+", " ", plain.replace("đ", "d")).strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(
        re.search(
            rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
            text,
        )
    )


def _find_aspect(text: str) -> dict | None:
    plain = _normalized_text(text)
    for aspect, topic, cues in _ASPECTS:
        if any(_contains_phrase(plain, cue) for cue in cues):
            return {"aspect": aspect, "topic": topic}
    return None


def _rule_sentiment(text: str) -> str | None:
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


def split_opinions(text: str) -> list[str]:
    """Split mixed feedback at contrast markers and clearly new comma topics."""
    if not isinstance(text, str) or not text.strip():
        return []

    sentence_parts = re.split(r"[.!?;\n]+", text.strip())
    opinions = []
    for sentence in sentence_parts:
        contrast_parts = re.split(
            r"\b(?:tuy\s+nhiên|nhưng(?:\s+mà)?|song)\b",
            sentence,
            flags=re.IGNORECASE,
        )
        for contrast_part in contrast_parts:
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
    """Extract opinion clauses, then classify sentiment and aspect per clause."""
    clauses = split_opinions(text)
    if not clauses:
        raise ValueError("Không tìm thấy nội dung ý kiến để phân loại.")

    opinions = []
    for index, clause in enumerate(clauses, start=1):
        prediction = predict_feedback(clause, models)
        aspect_match = _find_aspect(clause)
        rule_sentiment = _rule_sentiment(clause)

        sentiment = rule_sentiment or prediction["sentiment"]
        topic = (
            aspect_match["topic"] if aspect_match else prediction["topic"]
        )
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
    """Predict sentiment and topic for each non-empty text in a batch."""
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


DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"

REPORT_SYSTEM_PROMPT = """Bạn viết một báo cáo ngắn bằng tiếng Việt dễ hiểu cho giáo viên đọc.

Cấu trúc bắt buộc (dùng đúng các tiêu đề markdown này):
## Tóm tắt nhanh
## Điểm tốt cần giữ
## Điểm cần cải thiện
## Đề xuất cho buổi học tới
## Kết luận

Quy tắc viết:
- Chỉ dùng số liệu và câu phản hồi được cung cấp trong prompt. Không bịa thêm
  con số, không bịa thêm phản hồi, không nhắc tới những điều không có trong dữ liệu.
- Số liệu phải khớp chính xác với dữ liệu được cho (mẫu số và phần trăm). Nêu
  số liệu trước, rồi mới đưa nhận xét.
- Mỗi nhận xét quan trọng phải có dẫn chứng nguyên văn ngắn trong dấu “ ” trích
  từ danh sách phản hồi được cho, rồi mới bình luận một câu ngắn.
- Câu ngắn, từ ngữ thường ngày, tránh từ hoa mỹ sáo rỗng.
- Phần "Đề xuất" viết 3-5 việc cụ thể, đánh số, gắn với đúng điểm cần cải thiện.
- Nếu dữ liệu quá ít để kết luận một điều nào đó, ghi rõ "Chưa đủ dữ liệu để kết luận".
- Không dùng trích dẫn học thuật, không thêm mục tài liệu tham khảo.
- Toàn bộ báo cáo khoảng 500-800 từ.
"""


def generate_report_text(
    api_key: str, model: str, prompt: str, *, timeout: int = 90
) -> str:
    """Gọi Gemini API (REST, thư viện chuẩn) và trả nội dung báo cáo dạng text."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Chưa có Gemini API key.")
    model_name = (model or "").strip() or DEFAULT_GEMINI_MODEL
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


def _migrate_feedback_csv() -> None:
    """Thêm cột session_date vào CSV cũ (suy từ created_at) nếu còn thiếu."""
    with FEEDBACK_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "session_date" in reader.fieldnames:
            return
        rows = list(reader)
    for row in rows:
        row["session_date"] = _vn_date_iso(row.get("created_at", ""))
    with FEEDBACK_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=FEEDBACK_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def save_feedback(
    submission_token: str,
    text: str,
    opinions: list[dict],
    session_date: str | None = None,
) -> None:
    """Append all clauses from one anonymous submission exactly once."""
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

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    session_date = session_date or _vn_date_iso(created_at)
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
        }
        for opinion in opinions
    ]
    write_header = not FEEDBACK_PATH.exists() or FEEDBACK_PATH.stat().st_size == 0
    encoding = "utf-8-sig" if write_header else "utf-8"
    with FEEDBACK_PATH.open("a", encoding=encoding, newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FEEDBACK_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(records)


def load_feedback() -> pd.DataFrame:
    """Read the local CSV, newest first; return an empty frame before first submit."""
    if not FEEDBACK_PATH.is_file() or FEEDBACK_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)
    feedback = pd.read_csv(FEEDBACK_PATH, encoding="utf-8-sig")
    missing = set(FEEDBACK_COLUMNS) - set(feedback.columns)
    if missing - {"session_date"}:
        raise ValueError(f"CSV phản hồi thiếu cột: {sorted(missing)}")
    if "session_date" in missing:  # CSV cũ: ngày buổi học = ngày gửi (giờ VN)
        feedback["session_date"] = feedback["created_at"].map(_vn_date_iso)
    feedback = feedback[FEEDBACK_COLUMNS]
    return feedback.sort_values(
        ["created_at", "opinion_index"],
        ascending=[False, True],
    ).reset_index(drop=True)
