# Giao diện học sinh: viết phản hồi -> xem hệ thống đọc các ý -> chủ động gửi ẩn danh.
#
# Luồng sử dụng:
#   1. Học sinh chọn ngày học của buổi và nhập phản hồi (không thu tên, không
#      có ô đăng nhập/định danh).
#   2. Bấm "Phân tích phản hồi": gọi predict_opinions() để tách câu thành từng
#      ý và gắn nhãn cảm xúc / khía cạnh. Kết quả chỉ hiện để học sinh kiểm tra,
#      CHƯA ghi vào data/feedback.csv.
#   3. Khi bấm "Gửi phản hồi ẩn danh", save_feedback() mới lưu các ý vào CSV.
#      Nội dung hoặc ngày học thay đổi thì kết quả phân tích cũ bị bỏ để tránh
#      gửi nhầm.
#
# Học từ Buoi_7/streamlit_chat.py (bố cục một trang Streamlit) và
# Buoi_9/EduFeedback/app.py (trang học sinh: kết quả phân tích hiện cạnh ô
# nhập, chỉ ghi dữ liệu sau khi học sinh xác nhận gửi).

from datetime import date
import html
import uuid

import streamlit as st

from app_utils import (
    apply_app_styles,
    highlight_feedback_text,
    load_models,
    load_teachers,
    month_week_label,
    opinion_tags_html,
    predict_opinions,
    save_feedback,
    ui_sentiment_label,
)

# --- Hằng số giao diện -------------------------------------------------------
# Thứ tự theo date.weekday(): Thứ Hai = 0 ... Chủ Nhật = 6.
_WEEKDAYS_VI = [
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
]

# --- Cấu hình trang và CSS dùng chung ---------------------------------------
st.set_page_config(
    page_title="Gửi phản hồi",
    page_icon=":material/school:",
    layout="centered",
)

apply_app_styles()


@st.cache_resource
def cached_models():
    """Nạp 2 model một lần cho cả phiên, tránh đọc lại file .joblib mỗi rerun."""
    return load_models()


@st.dialog("Chi tiết từng ý")
def show_analysis_detail(opinions: list[dict], session_date: str) -> None:
    """Popup xem từng ý và độ tin cậy (mở bằng nút 'Chi tiết')."""
    try:
        chosen = date.fromisoformat(session_date)
        st.caption(
            f"Ngày học: {_WEEKDAYS_VI[chosen.weekday()]}, {chosen:%d/%m/%Y} · "
            f"{month_week_label(chosen)}"
        )
    except ValueError:
        pass
    for opinion in opinions:
        st.markdown(
            '<div class="feedback-card" style="margin-bottom:8px">'
            f'<div class="card-top"><span>Ý {opinion["opinion_index"]}</span>'
            f"<span>{ui_sentiment_label(opinion['sentiment'])}</span></div>"
            f'<div class="card-text" style="margin-bottom:10px">'
            f"{highlight_feedback_text(opinion['opinion_text'], [opinion])}</div>"
            f"{opinion_tags_html([opinion])}"
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption("Độ tin cậy của hệ thống (chỉ để tham khảo):")
        for title, key in (
            ("Cảm xúc", "sentiment_alternatives"),
            ("Chủ đề", "topic_alternatives"),
        ):
            parts = ", ".join(
                f"{item['label']} {item['confidence']:.0%}" for item in opinion[key]
            )
            st.caption(f"• {title}: {parts}")
        st.caption(
            f"Khía cạnh: {opinion['aspect']} · Nhận diện cảm xúc bằng "
            f"{opinion['sentiment_source'].lower()} · Nhận diện chủ đề bằng "
            f"{opinion['topic_source'].lower()}"
        )
    st.caption(
        "Phần này chỉ hỗ trợ xem kết quả; giáo viên vẫn đọc phản hồi gốc của bạn."
    )
    if st.button("Đóng", width="stretch"):
        st.rerun()


# --- Phần giới thiệu 3 bước --------------------------------------------------
st.markdown(
    '<p class="app-title">Gửi phản hồi cho giáo viên</p>'
    '<p class="app-meta">Ẩn danh · Giáo viên chỉ đọc nội dung ý kiến, '
    "không thấy danh tính của bạn</p>",
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="steps-card">
      <div><span class="step-num">1</span>
        <div class="step-title">Viết phản hồi</div>
        <div class="step-desc">Kể điều đang tốt hoặc điều cần cải thiện.</div></div>
      <div><span class="step-num">2</span>
        <div class="step-title">Kiểm tra kết quả</div>
        <div class="step-desc">Xem hệ thống đã tách và hiểu đúng ý của bạn chưa.</div></div>
      <div><span class="step-num">3</span>
        <div class="step-title">Xác nhận gửi</div>
        <div class="step-desc">Chỉ khi bạn bấm gửi, phản hồi ẩn danh mới được lưu.</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Bước 1: chọn ngày học, giáo viên và nhập phản hồi ----------------------
teachers = load_teachers()
if not teachers:
    st.warning(
        "Chưa có giáo viên nào để nhận phản hồi. "
        "Hãy báo giáo viên thêm giáo viên trong giao diện quản lý."
    )
else:
    # Nếu giáo viên đang chọn bị xoá khỏi danh sách thì bỏ lựa chọn cũ.
    if st.session_state.get("hs_teacher") not in teachers:
        st.session_state.pop("hs_teacher", None)

with st.form("feedback_form", clear_on_submit=False):
    if teachers:
        chosen_teacher = st.selectbox(
            "Giáo viên nhận xét",
            teachers,
            key="hs_teacher",
            help="Chọn giáo viên mà phản hồi này muốn gửi tới.",
        )
    else:
        chosen_teacher = None
    chosen_date = st.date_input(
        "Ngày học của buổi này",
        value=date.today(),
        min_value=date(2020, 1, 1),
        max_value=date.today(),
        key="hs_session_date",
        help=(
            "Chọn đúng ngày buổi học mà bạn đang phản hồi. Hệ thống sẽ xếp phản hồi "
            "vào tháng và tuần thứ mấy của tháng theo ngày này."
        ),
    )
    feedback_text = st.text_area(
        "1 · Viết phản hồi của bạn",
        placeholder=(
            "Ví dụ: Giáo viên giảng dễ hiểu nhưng bài tập tuần này hơi nhiều, "
            "em không đủ thời gian hoàn thành."
        ),
        height=150,
        max_chars=2000,
        help="Mô tả một trải nghiệm cụ thể sẽ giúp giáo viên hiểu rõ hơn.",
    )
    analyze_clicked = st.form_submit_button(
        "Phân tích phản hồi",
        type="primary",
        width="stretch",
        disabled=not teachers,
    )

# Bấm phân tích: chỉ tạo kết quả tạm trong session_state, chưa ghi CSV.
if analyze_clicked:
    if chosen_teacher is None:
        st.error("Chưa có giáo viên nào để nhận phản hồi.")
    elif not feedback_text.strip():
        st.error("Hãy nhập nội dung phản hồi trước khi phân tích.")
    else:
        try:
            models = cached_models()
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()
        try:
            opinions = predict_opinions(feedback_text.strip(), models)
        except ValueError as error:
            st.error(str(error))
        else:
            # Mỗi lần phân tích tạo token riêng cho lần gửi này; save_feedback
            # dùng token để tránh ghi trùng cùng một lần gửi.
            st.session_state["student_analysis"] = {
                "text": feedback_text.strip(),
                "opinions": opinions,
                "session_date": chosen_date.isoformat(),
                "teacher": chosen_teacher,
                "token": str(uuid.uuid4()),
                "submitted": False,
            }

# Kết quả cũ không còn khớp ô nhập hiện tại thì ẩn đi, bắt phân tích lại.
analysis = st.session_state.get("student_analysis")
if analysis and (
    analysis["text"] != feedback_text.strip()
    or analysis.get("session_date") != chosen_date.isoformat()
    or analysis.get("teacher") != chosen_teacher
):
    analysis = None
    st.info(
        "Nội dung, ngày học hoặc giáo viên nhận xét đã thay đổi. "
        "Hãy phân tích lại để cập nhật kết quả ở bước 2."
    )

# --- Bước 2: hiển thị kết quả hệ thống đọc được ------------------------------
if analysis:
    opinions = analysis["opinions"]
    st.markdown(
        '<p class="section-title">2 · Hệ thống đọc được ý của bạn như thế nào</p>'
        '<p class="section-sub">Hãy kiểm tra xem đã đúng ý bạn chưa. '
        "Nếu một ý bị hiểu sai, sửa lại nội dung ở trên rồi phân tích lại.</p>",
        unsafe_allow_html=True,
    )
    try:
        chosen = date.fromisoformat(analysis.get("session_date", ""))
    except ValueError:
        chosen = date.today()
    st.markdown(
        '<div class="feedback-card">'
        '<div class="card-top"><span>Phản hồi gốc của bạn</span>'
        f"<span>{len(opinions)} ý · {chosen:%d/%m/%Y}</span></div>"
        f'<div class="card-text">{highlight_feedback_text(analysis["text"], opinions)}</div>'
        f"{opinion_tags_html(opinions)}"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p class="section-sub">Ngày học: {_WEEKDAYS_VI[chosen.weekday()]}, '
        f"{chosen:%d/%m/%Y} · {month_week_label(chosen)}</p>"
        f'<p class="section-sub">Giáo viên nhận xét: '
        f'{html.escape(str(analysis.get("teacher") or ""))}</p>'
        '<p class="section-sub">Màu xanh là ý tích cực, màu đỏ là ý tiêu cực, '
        "gạch đứt là ý trung tính (chưa rõ).</p>",
        unsafe_allow_html=True,
    )

    _, detail_col = st.columns([4, 1])
    with detail_col:
        if st.button(
            "Chi tiết",
            key=f"detail_all_{analysis['token']}",
            width="stretch",
            help="Xem từng ý và độ tin cậy của hệ thống",
        ):
            show_analysis_detail(opinions, analysis.get("session_date", ""))

    # --- Bước 3: học sinh xác nhận mới ghi CSV ẩn danh ----------------------
    # Nút gửi nằm trong form riêng để chỉ kích hoạt khi bấm submit.
    if analysis["submitted"]:
        st.success("Cảm ơn bạn! Phản hồi đã được gửi ẩn danh để giáo viên tổng hợp.")
    else:
        st.markdown(
            '<p class="section-title">3 · Kiểm tra xong thì gửi cho giáo viên</p>'
            '<p class="section-sub">Phản hồi chỉ được lưu sau khi bạn xác nhận. '
            "Không cần ghi tên trong nội dung.</p>",
            unsafe_allow_html=True,
        )
        with st.form("submit_analyzed_feedback"):
            submitted = st.form_submit_button(
                "Gửi phản hồi ẩn danh", type="primary", width="stretch"
            )
        if submitted:
            try:
                save_feedback(
                    analysis["token"],
                    analysis["text"],
                    analysis["opinions"],
                    session_date=analysis.get("session_date") or None,
                    teacher=analysis.get("teacher") or None,
                )
            except OSError as error:
                st.error(f"Không lưu được phản hồi: {error}")
            else:
                analysis["submitted"] = True
                st.session_state["student_analysis"] = analysis
                st.success(
                    "Cảm ơn bạn! Phản hồi đã được gửi ẩn danh để giáo viên tổng hợp."
                )

st.caption(
    "Phân loại cảm xúc và chủ đề chỉ hỗ trợ tổng hợp; "
    "giáo viên vẫn sẽ đọc phản hồi gốc của bạn."
)
