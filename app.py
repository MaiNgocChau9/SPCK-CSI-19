# Điểm chạy duy nhất cho cả học sinh và giáo viên.
#
# Chạy: streamlit run app.py
# Thanh điều hướng phía trên cho phép chuyển giữa 2 trang:
#   - Học sinh  -> app_hs.py
#   - Giáo viên -> app_gv.py
# Hai trang vẫn dùng chung app_utils.py và dữ liệu trong thư mục data/.

import streamlit as st

st.set_page_config(
    page_title="Phản hồi lớp học",
    page_icon=":material/school:",
    layout="centered",
)

navigation = st.navigation(
    [
        st.Page(
            "app_hs.py",
            title="Học sinh",
            icon=":material/school:",
            url_path="hoc-sinh",
            default=True,
        ),
        st.Page(
            "app_gv.py",
            title="Giáo viên",
            icon=":material/analytics:",
            url_path="giao-vien",
        ),
    ],
    position="sidebar",
    expanded=True,
)
navigation.run()
