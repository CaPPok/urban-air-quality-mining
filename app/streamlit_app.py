"""Urban Air editorial Streamlit app. Run from repository root."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(
    page_title="Urban Air · PM2.5",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

try:
    from app.presentation import CSS, active_nav_css
    from app.views import overview, exploration, prediction, insights
except ImportError as exc:
    st.error(f"Thiếu dependency: {exc}. Cài bằng: python -m pip install -r app/requirements.txt")
    st.stop()

PAGES = {
    "Tổng quan": overview,
    "Khám phá dữ liệu": exploration,
    "Dự báo": prediction,
    "Insights": insights,
}
NAV_IDS = {
    "Tổng quan": "overview",
    "Khám phá dữ liệu": "exploration",
    "Dự báo": "prediction",
    "Insights": "insights",
}


def navigate_to(page: str) -> None:
    """Streamlit executes callbacks BEFORE the automatic rerun.

    The widget keys remain stable across pages, preventing temporary
    duplicate buttons/remounts and removing the second `st.rerun()`.
    """
    st.session_state["ua_page"] = page


if st.session_state.get("ua_page") not in PAGES:
    st.session_state["ua_page"] = "Tổng quan"

# Only the selected CSS selector changes; no button key or widget type changes.
st.markdown(
    CSS.replace("</style>", active_nav_css(NAV_IDS[st.session_state["ua_page"]]) + "</style>"),
    unsafe_allow_html=True,
)

with st.container(key="ua_site_header"):
    columns = st.columns(
        [3.0, 0.82, 1.28, 0.76, 0.72, 2.8],
        gap="small",
        vertical_alignment="center",
    )
    with columns[0]:
        # Leaf mark replaces the old boxed "UA" logo.
        st.markdown(
            '<div class="ua-brand">'
            '<svg class="ua-leaf" viewBox="0 0 34 34" aria-hidden="true" focusable="false">'
            '<path d="M29 4C15 4 7 11 7 22c0 3 1 5 3 7 13 1 21-8 19-25Z" fill="#215B45"/>'
            '<path d="M5 31C10 21 17 15 25 10" stroke="#ffffff" stroke-width="1.8" fill="none" stroke-linecap="round"/>'
            '</svg>'
            '<span class="ua-brand-wordmark"><strong>URBAN AIR</strong>'
            '<small>Urban Air Quality Mining</small></span></div>',
            unsafe_allow_html=True,
        )

    # Stable keys + on_click callback = exactly one automatic rerun.
    for column, label in zip(columns[1:5], PAGES):
        with column:
            st.button(
                label,
                key=f"ua_nav_{NAV_IDS[label]}",
                type="secondary",
                width="stretch",
                on_click=navigate_to,
                args=(label,),
            )

    with columns[5]:
        st.markdown(
            '<div class="ua-header-status"><span class="ua-status-dot"></span>'
            '<span>Dữ liệu lịch sử <b>·</b> Trạm CMT8</span></div>',
            unsafe_allow_html=True,
        )

PAGES[st.session_state["ua_page"]]()

st.markdown(
    '<div class="ua-footer">URBAN AIR &nbsp;·&nbsp; Urban Air Quality Mining '
    '&nbsp;·&nbsp; Dữ liệu lịch sử &nbsp;·&nbsp; Giờ Việt Nam (UTC+7)</div>',
    unsafe_allow_html=True,
)
