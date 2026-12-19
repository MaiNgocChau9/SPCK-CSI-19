# Giao diện giáo viên: xem lại phản hồi ẩn danh của học sinh theo Tháng ->
# Tuần -> Buổi -> Giáo viên, gồm 4 tab Tổng hợp / Chi tiết / Báo cáo / Quản lý.
#
# Luồng sử dụng:
#   1. Đọc data/feedback.csv (mỗi ý một dòng), gắn nhãn Tháng/Tuần/Buổi từ
#      ngày học sinh chọn (session_date) rồi lọc theo selectbox.
#   2. Tab "Tổng hợp": số phản hồi, tỉ lệ tích cực/tiêu cực/chưa rõ và danh
#      sách ý theo hai cột tích cực - tiêu cực.
#   3. Tab "Chi tiết": từng phản hồi gốc được tô màu theo cảm xúc của từng ý,
#      lọc thêm theo cảm xúc/chủ đề, tải CSV các ý đang xem và xóa từng lần gửi.
#   4. Tab "Báo cáo": dựng prompt từ đúng số liệu bộ lọc hiện tại, gọi Gemini
#      qua generate_report_text() (xem app_utils.py) để viết báo cáo ngắn.
#   5. Tab "Quản lý": thêm phản hồi thủ công (dùng model như app học sinh) và
#      thêm/bớt giáo viên trong data/teachers.csv. Xóa giáo viên không xóa phản
#      hồi cũ của họ.
#
# Học từ Buoi_7_deploy/streamlit_chat.py (đọc GEMINI_API_KEY từ st.secrets
# rồi .env/biến môi trường) và Buoi_9/EduFeedback/app.py (bố cục dashboard
# giáo viên, bảng màu và cách trình bày số liệu).

import os
from datetime import date
import html
import uuid

import pandas as pd
import streamlit as st

from app_utils import (
    DEFAULT_GEMINI_MODEL,
    UNASSIGNED_TEACHER,
    add_teacher,
    apply_app_styles,
    delete_feedback,
    generate_report_text,
    highlight_feedback_text,
    load_env_file,
    load_feedback,
    load_models,
    load_teachers,
    opinion_tags_html,
    predict_opinions,
    remove_teacher,
    save_feedback,
    ui_sentiment_label,
    week_of_month,
)

# --- Cấu hình trang và nạp dữ liệu phản hồi ---------------------------------
st.set_page_config(
    page_title="Phản hồi lớp học",
    page_icon=":material/analytics:",
    layout="centered",
)

apply_app_styles()


@st.cache_resource
def cached_models():
    """Nạp 2 model một lần cho cả phiên khi giáo viên thêm phản hồi thủ công."""
    return load_models()


try:
    feedback = load_feedback()
except (OSError, ValueError) as error:
    st.error(f"Không đọc được file phản hồi: {error}")
    st.stop()

notice = st.session_state.pop("gv_notice", "")


def enrich_periods(frame: pd.DataFrame) -> pd.DataFrame:
    """Gắn nhãn Tháng / Tuần thứ mấy của tháng / Buổi vào từng ý.

    Ngày buổi học lấy từ cột session_date do học sinh chọn khi gửi;
    dữ liệu cũ không có cột này thì dùng ngày gửi (giờ VN).
    Tuần bắt đầu từ thứ Hai; tuần chứa ngày 1 của tháng là tuần 1.
    """
    out = frame.copy()
    # created_at lưu UTC -> đổi sang giờ Việt Nam để hiển thị và suy ngày gửi.
    created = pd.to_datetime(out["created_at"], utc=True, errors="coerce")
    local = created.dt.tz_convert("Asia/Ho_Chi_Minh")
    out["_local"] = local

    chosen = pd.to_datetime(out.get("session_date"), errors="coerce")
    log_dates = local.dt.date
    date_list = [
        chosen_date.date() if not pd.isna(chosen_date) else log_date
        for chosen_date, log_date in zip(chosen, log_dates)
    ]
    out["_date"] = date_list
    out["_monday"] = [
        pd.NaT if pd.isna(d) else pd.Timestamp(d) - pd.Timedelta(days=d.weekday())
        for d in date_list
    ]

    def month_key(d):
        return "unknown" if pd.isna(d) else f"{d.year:04d}-{d.month:02d}"

    def month_label(d):
        return "Không rõ tháng" if pd.isna(d) else f"Tháng {d.month}/{d.year}"

    def wom(d):
        return 1 if pd.isna(d) else week_of_month(d)

    out["_month_key"] = out["_date"].map(month_key)
    out["_month_label"] = out["_date"].map(month_label)
    out["_wom"] = out["_date"].map(wom)
    out["_week_id"] = out["_month_key"] + "|" + out["_wom"].astype(str)
    out["_week_short"] = out["_wom"].map(lambda n: f"Tuần {n}")

    # Đánh số Buổi 1, 2, ... trong mỗi (tháng, tuần) theo ngày tăng dần
    session_number = {}
    for week_id, group in out.groupby("_week_id", sort=False):
        for i, day in enumerate(sorted({str(d) for d in group["_date"] if not pd.isna(d)}), 1):
            session_number[f"{week_id}|{day}"] = i

    def session_num(row):
        if pd.isna(row["_date"]):
            return 1
        return session_number.get(f"{row['_week_id']}|{row['_date']}", 1)

    out["_session_num"] = out.apply(session_num, axis=1)
    out["_session_short"] = out["_session_num"].map(lambda n: f"Buổi {n}")
    out["_session_label"] = out.apply(
        lambda r: (
            r["_session_short"]
            if pd.isna(r["_date"])
            else f"{r['_session_short']} ({pd.Timestamp(r['_date']):%d/%m})"
        ),
        axis=1,
    )
    out["_session_id"] = out["_week_id"] + "|" + out["_session_short"]
    out["_ui_label"] = out["sentiment"].map(ui_sentiment_label)
    return out


if not feedback.empty:
    feedback = enrich_periods(feedback)
    teacher_labels = feedback["teacher"].fillna("").astype(str).str.strip()
    feedback["_teacher_label"] = teacher_labels.mask(
        teacher_labels.eq(""), UNASSIGNED_TEACHER
    )


# --- Đọc khóa Gemini và dựng prompt báo cáo ----------------------------------
def _secret_or_env(name: str) -> str:
    """Đọc khóa từ st.secrets, rồi .env (local), rồi biến môi trường."""
    value = ""
    try:
        value = str(st.secrets[name] or "")
    except Exception:
        value = ""
    if value.strip():
        return value.strip()
    load_env_file()
    return os.environ.get(name, "").strip()


def build_report_prompt(scoped: pd.DataFrame, period_text: str) -> str:
    """Dựng prompt báo cáo từ đúng số liệu của bộ lọc hiện tại."""
    total = len(scoped)
    students = int(scoped["submission_token"].nunique()) if total else 0
    counts = scoped["_ui_label"].value_counts()
    pos, neg = int(counts.get("Tích cực", 0)), int(counts.get("Tiêu cực", 0))
    unk = int(counts.get("Chưa rõ", 0))

    def pct(n: int) -> str:
        return f"{n / total:.0%}" if total else "0%"

    aspect_lines = []
    for aspect, group in scoped.groupby("aspect", sort=False):
        c = group["_ui_label"].value_counts()
        aspect_lines.append(
            f"- {aspect}: {len(group)} ý (tích cực {int(c.get('Tích cực', 0))}, "
            f"tiêu cực {int(c.get('Tiêu cực', 0))}, "
            f"chưa rõ {int(c.get('Chưa rõ', 0))})"
        )

    def clip(text, limit=280) -> str:
        return " ".join(str(text).split())[:limit]

    def opinion_lines(label: str, limit=60) -> str:
        rows = scoped.loc[scoped["_ui_label"] == label].head(limit)
        if rows.empty:
            return "- (không có)"
        return "\n".join(
            f'- “{clip(row["opinion_text"])}” ({row["aspect"]})'
            for _, row in rows.iterrows()
        )

    return f"""Hãy viết báo cáo phản hồi lớp học cho khoảng thời gian: {period_text}.

SỐ LIỆU CHÍNH (chỉ được dùng đúng các con số này):
- Số phản hồi gốc: {students}
- Tổng số ý kiến được tách: {total}
- Ý tích cực: {pos} ({pct(pos)})
- Ý tiêu cực: {neg} ({pct(neg)})
- Ý chưa rõ/trung tính: {unk} ({pct(unk)})

SỐ Ý THEO CHỦ ĐỀ:
{chr(10).join(aspect_lines) or "- (không có)"}

CÁC Ý TÍCH CỰC (dẫn chứng):
{opinion_lines("Tích cực")}

CÁC Ý TIÊU CỰC (dẫn chứng):
{opinion_lines("Tiêu cực")}
"""


# --- Bộ lọc Tháng -> Tuần -> Buổi -> Giáo viên ------------------------------
# Tiêu đề (điền sau khi biết bộ lọc bên dưới) + bộ chọn Tháng/Tuần/Buổi/GV
header_slot = st.empty()

ALL_MONTHS = "Tất cả các tháng"
ALL_WEEKS = "Tất cả các tuần"
ALL_SESSIONS = "Tất cả các buổi"
ALL_TEACHERS = "Tất cả giáo viên"
st.session_state.setdefault("gv_month", ALL_MONTHS)
st.session_state.setdefault("gv_week", ALL_WEEKS)
st.session_state.setdefault("gv_session", ALL_SESSIONS)

if feedback.empty:
    scoped = feedback
    student_count = 0
    period_text = "Chưa có dữ liệu"
    meta_text = "Chưa có phản hồi nào"
else:
    month_options = [ALL_MONTHS] + list(
        feedback.drop_duplicates("_month_label")
        .sort_values("_month_key")["_month_label"]
        .tolist()
    )
    if st.session_state.get("gv_month") not in month_options:
        st.session_state["gv_month"] = ALL_MONTHS
    month_col, week_col, session_col = st.columns([1, 1, 1])
    with month_col:
        selected_month = st.selectbox("Tháng", month_options, key="gv_month")
    # Đổi tháng thì tuần/buổi đã chọn không còn hợp lệ -> đặt lại về "Tất cả".
    if st.session_state.get("_gv_prev_month", selected_month) != selected_month:
        st.session_state["gv_week"] = ALL_WEEKS
        st.session_state["gv_session"] = ALL_SESSIONS
    st.session_state["_gv_prev_month"] = selected_month

    month_source = (
        feedback
        if selected_month == ALL_MONTHS
        else feedback.loc[feedback["_month_label"] == selected_month]
    )
    ordered_weeks = (
        month_source.drop_duplicates("_week_id")
        .sort_values(["_month_key", "_wom", "_monday"])
        .copy()
    )
    week_monday = month_source.groupby("_week_id")["_monday"].min()

    def week_range(week_id: str) -> str:
        """Khoảng ngày Thứ Hai - Chủ Nhật của tuần, ví dụ ' (07/12 – 13/12/2026)'."""
        start = week_monday.get(week_id)
        if start is None or pd.isna(start):
            return ""
        end = pd.Timestamp(start) + pd.Timedelta(days=6)
        return f" ({start:%d/%m} – {end:%d/%m/%Y})"

    if selected_month == ALL_MONTHS:
        ordered_weeks["_display"] = (
            ordered_weeks["_week_short"]
            + " · "
            + ordered_weeks["_month_label"]
            + ordered_weeks["_week_id"].map(week_range)
        )
    else:
        ordered_weeks["_display"] = ordered_weeks["_week_short"] + ordered_weeks[
            "_week_id"
        ].map(week_range)
    week_options = [ALL_WEEKS] + ordered_weeks["_display"].tolist()
    week_id_by_label = dict(zip(ordered_weeks["_display"], ordered_weeks["_week_id"]))
    if st.session_state.get("gv_week") not in week_options:
        st.session_state["gv_week"] = ALL_WEEKS

    with week_col:
        selected_week = st.selectbox("Tuần", week_options, key="gv_week")
    # Đổi tuần cũng đặt lại buổi đang chọn để bộ lọc luôn khớp nhau.
    if st.session_state.get("_gv_prev_week", selected_week) != selected_week:
        st.session_state["gv_session"] = ALL_SESSIONS
    st.session_state["_gv_prev_week"] = selected_week

    week_source = (
        month_source
        if selected_week == ALL_WEEKS
        else month_source.loc[
            month_source["_week_id"] == week_id_by_label.get(selected_week)
        ]
    )
    ordered_sessions = (
        week_source.drop_duplicates("_session_id")
        .sort_values(["_monday", "_date"])
        .copy()
    )
    if selected_week != ALL_WEEKS:
        ordered_sessions["_display"] = ordered_sessions["_session_label"]
    elif selected_month != ALL_MONTHS:
        ordered_sessions["_display"] = (
            ordered_sessions["_week_short"]
            + " · "
            + ordered_sessions["_session_label"]
        )
    else:
        ordered_sessions["_display"] = (
            ordered_sessions["_month_label"]
            + " · "
            + ordered_sessions["_week_short"]
            + " · "
            + ordered_sessions["_session_label"]
        )
    session_options = [ALL_SESSIONS] + ordered_sessions["_display"].tolist()
    session_id_by_label = dict(
        zip(ordered_sessions["_display"], ordered_sessions["_session_id"])
    )
    if st.session_state.get("gv_session") not in session_options:
        st.session_state["gv_session"] = ALL_SESSIONS

    with session_col:
        selected_session = st.selectbox("Buổi", session_options, key="gv_session")

    # Bộ lọc giáo viên: gồm cả giáo viên đã bị xóa nhưng còn phản hồi cũ và
    # nhãn "Chưa phân công" của dữ liệu cũ chưa gắn giáo viên.
    current_teachers = load_teachers()
    history_teachers = feedback["_teacher_label"].drop_duplicates().tolist()
    teacher_options = (
        [ALL_TEACHERS]
        + current_teachers
        + [name for name in history_teachers if name and name not in current_teachers]
    )
    if st.session_state.get("gv_teacher") not in teacher_options:
        st.session_state["gv_teacher"] = ALL_TEACHERS
    selected_teacher = st.selectbox("Giáo viên nhận xét", teacher_options, key="gv_teacher")

    # Áp lần lượt các bộ lọc lên toàn bộ dữ liệu; scoped là các ý đang xem.
    scoped = feedback
    if selected_month != ALL_MONTHS:
        scoped = scoped.loc[scoped["_month_label"] == selected_month]
    if selected_week != ALL_WEEKS:
        scoped = scoped.loc[scoped["_week_id"] == week_id_by_label.get(selected_week)]
    if selected_session != ALL_SESSIONS:
        scoped = scoped.loc[
            scoped["_session_id"] == session_id_by_label.get(selected_session)
        ]
    if selected_teacher != ALL_TEACHERS:
        scoped = scoped.loc[scoped["_teacher_label"] == selected_teacher]

    student_count = int(scoped["submission_token"].nunique()) if not scoped.empty else 0
    latest_text = ""
    if not scoped.empty and scoped["_local"].notna().any():
        latest = scoped["_local"].max()
        latest_text = f" · Cập nhật gần nhất {latest:%d/%m/%Y %H:%M}"
    meta_text = (
        f"{student_count} phản hồi · {len(scoped)} ý chính{latest_text}"
        if not scoped.empty
        else "Không có dữ liệu trong khoảng thời gian đã chọn"
    )
    period_text = (
        f"{selected_month} · {selected_week} · {selected_session} · {selected_teacher}"
    )

header_slot.markdown(
    '<p class="app-title">Phản hồi lớp học</p>'
    f'<p class="app-meta">{html.escape(meta_text)}</p>'
    '<div style="height:14px"></div>',
    unsafe_allow_html=True,
)
if notice:
    st.success(notice)

tab_summary, tab_detail, tab_report, tab_manage = st.tabs(
    ["Tổng hợp", "Chi tiết", "Báo cáo", "Quản lý"]
)

# --- Tab Tổng hợp: số phản hồi, phân bổ cảm xúc, chủ đề, 2 cột ý kiến --------
with tab_summary:
    if scoped.empty:
        st.info("Chưa có phản hồi phù hợp với bộ lọc hiện tại.")
    else:
        pos_rows = scoped.loc[scoped["_ui_label"] == "Tích cực"]
        neg_rows = scoped.loc[scoped["_ui_label"] == "Tiêu cực"]
        unk_count = int(scoped["_ui_label"].eq("Chưa rõ").sum())
        total = len(scoped) or 1

        topic_counts = scoped["aspect"].value_counts()
        topic_html = "".join(
            f'<span class="topic-pill">{html.escape(str(name))} ({count})</span>'
            for name, count in topic_counts.items()
        ) or '<span class="sum-empty">—</span>'
        unk_text = f" · {unk_count} chưa rõ" if unk_count else ""
        summary_html = f"""
        <div class="summary-card">
          <div>
            <div class="sum-label">Phản hồi</div>
            <div class="sum-val">{student_count}</div>
            <div class="sum-sub">{len(scoped)} ý chính</div>
          </div>
          <div>
            <div class="sum-label">Phân bổ ý kiến</div>
            <div class="sum-val-sm">{len(pos_rows)} tích cực · {len(neg_rows)} tiêu cực{unk_text}</div>
            <div class="stacked-bar">
              <div class="bar-pos" style="width:{len(pos_rows) / total * 100:.1f}%"></div>
              <div class="bar-neg" style="width:{len(neg_rows) / total * 100:.1f}%"></div>
              <div class="bar-unk" style="width:{unk_count / total * 100:.1f}%"></div>
            </div>
          </div>
          <div>
            <div class="sum-label">Chủ đề được nhắc tới</div>
            <div class="topic-row">{topic_html}</div>
          </div>
        </div>
        """
        st.markdown(summary_html, unsafe_allow_html=True)

        show_session = selected_session == ALL_SESSIONS

        def summary_list(rows: pd.DataFrame, empty_msg: str) -> str:
            """Danh sách ý kiến của một cột; kèm số buổi khi đang xem nhiều buổi."""
            if rows.empty:
                return f'<span class="sum-empty">{empty_msg}</span>'
            items = "".join(
                "<li><span>{}</span><span class=\"sum-meta\">{}"
                "{}</span></li>".format(
                    html.escape(str(row["opinion_text"])),
                    html.escape(str(row["aspect"])),
                    f" · {html.escape(str(row['_session_short']))}" if show_session else "",
                )
                for _, row in rows.iterrows()
            )
            return f'<ul class="sum-list">{items}</ul>'

        table_html = f"""
        <div class="summary-table-wrap">
          <table class="summary-table">
            <thead><tr>
              <th>Đánh giá tích cực ({len(pos_rows)})</th>
              <th>Đánh giá tiêu cực ({len(neg_rows)})</th>
            </tr></thead>
            <tbody><tr>
              <td data-label="Đánh giá tích cực">{summary_list(pos_rows, "Chưa có đánh giá tích cực.")}</td>
              <td data-label="Đánh giá tiêu cực">{summary_list(neg_rows, "Không có đánh giá tiêu cực.")}</td>
            </tr></tbody>
          </table>
        </div>
        <p class="hint-text">Ý chưa được phân loại (trung tính) không nằm trong hai cột trên.</p>
        """
        st.markdown(table_html, unsafe_allow_html=True)

# --- Tab Chi tiết: từng phản hồi gốc, tô màu theo ý, kèm bộ lọc riêng --------
with tab_detail:
    if scoped.empty:
        st.info("Chưa có phản hồi phù hợp với bộ lọc hiện tại.")
    else:
        filter_col, topic_col = st.columns([3, 1])
        with filter_col:
            sentiment_filter = st.segmented_control(
                "Lọc theo cảm xúc",
                ["Tất cả", "Tiêu cực", "Tích cực", "Chưa phân loại"],
                default="Tất cả",
                key="gv_sentiment_filter",
            )
        with topic_col:
            topic_options = ["Tất cả chủ đề"] + sorted(
                scoped["aspect"].dropna().unique().tolist()
            )
            if st.session_state.get("gv_topic_filter") not in topic_options:
                st.session_state["gv_topic_filter"] = "Tất cả chủ đề"
            topic_filter = st.selectbox("Chủ đề", topic_options, key="gv_topic_filter")

        wanted_label = None
        if sentiment_filter == "Chưa phân loại":
            wanted_label = "Chưa rõ"
        elif sentiment_filter in ("Tiêu cực", "Tích cực"):
            wanted_label = sentiment_filter

        card_index = 0
        for token, submission in scoped.groupby("submission_token", sort=False):
            opinions = submission.to_dict("records")
            if wanted_label and not any(o["_ui_label"] == wanted_label for o in opinions):
                continue
            if topic_filter != "Tất cả chủ đề" and not any(
                o["aspect"] == topic_filter for o in opinions
            ):
                continue
            card_index += 1
            first = opinions[0]
            period = (
                f"{first['_month_label']} · {first['_week_short']} · "
                f"{first['_session_label']}"
            )
            created = first.get("_local")
            time_text = f"{created:%d/%m/%Y %H:%M}" if pd.notna(created) else ""
            original = str(first["feedback_text"])
            teacher_label = html.escape(
                str(first.get("_teacher_label") or UNASSIGNED_TEACHER)
            )
            card_html = f"""
            <div class="feedback-card">
              <div class="card-top">
                <span>Phản hồi #{card_index} · {html.escape(period)}</span>
                <span>{html.escape(time_text)}</span>
              </div>
              <div style="font-size:12px;color:var(--muted);margin:-4px 0 8px;">
                Giáo viên nhận xét: {teacher_label}
              </div>
              <div class="card-text">{highlight_feedback_text(original, opinions)}</div>
              {opinion_tags_html(opinions)}
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)
            with st.popover(
                f"Xóa phản hồi #{card_index}",
                key=f"gv_delete_pop_{token}",
                width="stretch",
            ):
                st.caption(
                    f"Xóa toàn bộ {len(opinions)} ý của phản hồi #{card_index}? "
                    "Thao tác này không thể hoàn tác."
                )
                if st.button(
                    "Xác nhận xóa phản hồi",
                    key=f"gv_delete_feedback_{token}",
                    type="primary",
                    width="stretch",
                ):
                    try:
                        removed = delete_feedback(str(token))
                    except OSError as error:
                        st.error(f"Không xóa được phản hồi: {error}")
                    else:
                        st.session_state["gv_notice"] = (
                            f"Đã xóa phản hồi #{card_index} ({removed} ý)."
                            if removed
                            else "Không tìm thấy phản hồi cần xóa."
                        )
                        st.rerun()

        if card_index == 0:
            st.markdown(
                '<div class="empty-box">Không tìm thấy phản hồi phù hợp với bộ lọc.</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<p class="hint-text">Màu xanh là ý tích cực, màu đỏ là ý tiêu cực, '
            "gạch đứt là ý chưa rõ. Nhãn dưới mỗi phản hồi cho biết chủ đề và cảm xúc của từng ý.</p>",
            unsafe_allow_html=True,
        )

        # Xuất đúng các ý đang lọc ở tab Chi tiết (không xuất cột nội bộ bắt đầu bằng _).
        export = scoped
        if wanted_label:
            export = export.loc[export["_ui_label"] == wanted_label]
        if topic_filter != "Tất cả chủ đề":
            export = export.loc[export["aspect"] == topic_filter]
        export_columns = [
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
        st.download_button(
            "Tải CSV các ý đã lọc",
            data=export[export_columns].to_csv(index=False).encode("utf-8-sig"),
            file_name="edufeedback_opinions.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption(
            "Các con số là kết quả tự động; giáo viên nên đối chiếu nội dung gốc "
            "(phần được tô màu) trước khi kết luận."
        )

# --- Tab Báo cáo: gọi Gemini với đúng số liệu của bộ lọc hiện tại ------------
with tab_report:
    st.markdown(
        '<p class="section-title">Báo cáo bằng Gemini</p>'
        '<p class="section-sub">Báo cáo ngắn, dễ hiểu, viết từ đúng số liệu và '
        f"phản hồi của bộ lọc hiện tại ({html.escape(period_text)}).</p>",
        unsafe_allow_html=True,
    )

    configured_key = _secret_or_env("GEMINI_API_KEY")
    configured_model = _secret_or_env("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    entered_key = ""
    with st.expander("Cài đặt Gemini API"):
        if configured_key:
            st.caption(
                "Đã có API key trong cấu hình máy (secrets/biến môi trường), "
                "không cần nhập lại."
            )
        else:
            entered_key = st.text_input(
                "Gemini API key",
                type="password",
                key="gv_gemini_key_input",
                help=(
                    "Lấy key miễn phí tại Google AI Studio, mục API keys. "
                    "Key chỉ dùng trong phiên này, app không lưu lại. Muốn đặt "
                    "lâu dài, ghi vào .streamlit/secrets.toml: "
                    'GEMINI_API_KEY = "<key của bạn>"'
                ),
            )
        model_name = st.text_input(
            "Tên model Gemini",
            value=configured_model,
            key="gv_gemini_model",
            help=(
                "Nếu báo lỗi không tìm thấy model, hãy đổi sang tên model "
                "khác mà tài khoản của bạn được dùng."
            ),
        )

    api_key = configured_key or entered_key.strip()
    if not api_key:
        st.warning(
            "Chưa có Gemini API key. Hãy nhập key trong mục 'Cài đặt Gemini API' "
            "ở trên (hoặc đặt GEMINI_API_KEY trong .streamlit/secrets.toml)."
        )
    if scoped.empty:
        st.info(
            "Chưa có phản hồi phù hợp với bộ lọc hiện tại nên chưa thể tạo báo cáo."
        )
    if st.button(
        "Tạo báo cáo bằng Gemini",
        type="primary",
        width="stretch",
        disabled=not api_key or scoped.empty,
    ):
        try:
            with st.spinner("Gemini đang đọc số liệu và viết báo cáo..."):
                report = generate_report_text(
                    api_key, model_name, build_report_prompt(scoped, period_text)
                )
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        else:
            st.session_state["gv_report"] = {
                "text": report,
                "period": period_text,
            }

    report_data = st.session_state.get("gv_report")
    if report_data:
        if report_data.get("period") != period_text:
            st.info(
                f"Báo cáo dưới đây được tạo cho '{report_data.get('period')}', "
                "khác với bộ lọc hiện tại. Hãy bấm 'Tạo báo cáo bằng Gemini' "
                "để tạo lại cho đúng khoảng đang chọn."
            )
        st.markdown(report_data["text"])
        file_stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M")
        st.download_button(
            "Tải báo cáo (.md)",
            data=report_data["text"].encode("utf-8"),
            file_name=f"bao-cao-phan-hoi-{file_stamp}.md",
            mime="text/markdown",
            width="stretch",
        )
        st.caption(
            "Báo cáo do Gemini viết từ số liệu của app; giáo viên nên đọc lại "
            "trước khi dùng. File .md có thể chuyển sang Word/PDF chuẩn A4 bằng "
            "skill bao-cao-hoc-tap (make.py) nếu cần nộp bản in."
        )

# --- Tab Quản lý: thêm phản hồi thủ công và quản lý danh sách giáo viên ------
with tab_manage:
    st.markdown(
        '<p class="section-title">Thêm phản hồi thủ công</p>'
        '<p class="section-sub">Dùng khi giáo viên muốn ghi lại phản hồi thu được '
        "ngoài giao diện học sinh (ví dụ phiếu giấy). Nội dung được tách ý và phân "
        "loại bằng cùng model với app học sinh rồi lưu vào data/feedback.csv.</p>",
        unsafe_allow_html=True,
    )
    manage_teachers = load_teachers()
    if not manage_teachers:
        st.warning(
            "Chưa có giáo viên nào trong danh sách. Hãy thêm giáo viên ở mục "
            "'Quản lý giáo viên' bên dưới trước khi thêm phản hồi."
        )
    else:
        if st.session_state.get("gv_add_feedback_teacher") not in manage_teachers:
            st.session_state.pop("gv_add_feedback_teacher", None)
        with st.form("gv_add_feedback_form", clear_on_submit=True):
            added_date = st.date_input(
                "Ngày học",
                value=date.today(),
                min_value=date(2020, 1, 1),
                max_value=date.today(),
                key="gv_add_feedback_date",
                help="Ngày buổi học mà phản hồi này thuộc về.",
            )
            added_teacher = st.selectbox(
                "Giáo viên nhận xét",
                manage_teachers,
                key="gv_add_feedback_teacher",
            )
            added_text = st.text_area(
                "Nội dung phản hồi",
                placeholder=(
                    "Ví dụ: Giáo viên giảng dễ hiểu nhưng bài tập tuần này hơi nhiều."
                ),
                height=140,
                max_chars=2000,
                key="gv_add_feedback_text",
                help="Mô tả một trải nghiệm cụ thể để hệ thống tách ý chính xác hơn.",
            )
            add_feedback_clicked = st.form_submit_button(
                "Lưu phản hồi",
                type="primary",
                width="stretch",
            )
        if add_feedback_clicked:
            if not added_text.strip():
                st.error("Hãy nhập nội dung phản hồi trước khi lưu.")
            else:
                try:
                    models = cached_models()
                    opinions = predict_opinions(added_text.strip(), models)
                    save_feedback(
                        str(uuid.uuid4()),
                        added_text.strip(),
                        opinions,
                        session_date=added_date.isoformat(),
                        teacher=added_teacher,
                    )
                except (FileNotFoundError, ValueError, OSError) as error:
                    st.error(str(error))
                else:
                    st.session_state["gv_notice"] = (
                        "Đã thêm phản hồi mới cho giáo viên "
                        f"'{added_teacher}'."
                    )
                    st.rerun()

    st.markdown(
        '<p class="section-title">Quản lý giáo viên</p>'
        '<p class="section-sub">Danh sách này dùng cho ô chọn giáo viên nhận xét '
        "ở app học sinh và khi thêm phản hồi thủ công. Xóa giáo viên khỏi danh "
        "sách không xóa phản hồi cũ của họ.</p>",
        unsafe_allow_html=True,
    )
    with st.form("gv_add_teacher_form", clear_on_submit=True):
        new_teacher = st.text_input(
            "Tên giáo viên mới",
            max_chars=80,
            placeholder="Ví dụ: Cô Nguyễn Thị Lan",
            key="gv_new_teacher_name",
        )
        add_teacher_clicked = st.form_submit_button(
            "Thêm giáo viên",
            width="stretch",
        )
    if add_teacher_clicked:
        try:
            added_name = add_teacher(new_teacher)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["gv_notice"] = f"Đã thêm giáo viên '{added_name}'."
            st.rerun()

    current_teachers = load_teachers()
    if not current_teachers:
        st.caption(
            "Danh sách giáo viên đang trống. Học sinh sẽ chưa gửi được phản hồi "
            "cho tới khi có ít nhất một giáo viên."
        )
    for index, teacher_name in enumerate(current_teachers):
        name_col, action_col = st.columns([4, 1])
        with name_col:
            st.markdown(
                f'<div style="padding:6px 0;">{html.escape(teacher_name)}</div>',
                unsafe_allow_html=True,
            )
        with action_col:
            with st.popover(
                "Xóa",
                key=f"gv_remove_teacher_pop_{index}",
                width="stretch",
            ):
                st.caption(
                    f"Xóa giáo viên '{teacher_name}' khỏi danh sách? "
                    "Phản hồi cũ của giáo viên vẫn được giữ nguyên."
                )
                if st.button(
                    "Xác nhận xóa",
                    key=f"gv_remove_teacher_{index}",
                    type="primary",
                    width="stretch",
                ):
                    if remove_teacher(teacher_name):
                        st.session_state["gv_notice"] = (
                            f"Đã xóa giáo viên '{teacher_name}' khỏi danh sách."
                        )
                    st.rerun()
