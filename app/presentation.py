"""Editorial, responsive visual system for Urban Air; no data or model I/O."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Quiet scientific-report palette — no default Plotly blue or red UI accent.
GREEN = "#215B45"
DEEP_GREEN = "#174333"
INK = "#212A27"
MUTED = "#5E6E66"
SAGE = "#859D90"
OCHRE = "#B27A42"
SLATE = "#536D70"
COLORS = [GREEN, SAGE, OCHRE, SLATE]

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root {
  --ua-forest: #215B45;
  --ua-forest-deep: #174333;
  --ua-ink: #212A27;
  --ua-muted: #5E6E66;
  --ua-line: #DCE4DE;
  --ua-surface: #F6F8F5;
  --ua-heading: 'Plus Jakarta Sans', 'Be Vietnam Pro', 'Segoe UI', Arial, sans-serif;
  --ua-body: 'Inter', 'Be Vietnam Pro', 'Segoe UI', Arial, sans-serif;
}
html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
button, input, textarea, select, label {
  font-family: var(--ua-body) !important;
}
.stApp, [data-testid="stAppViewContainer"] {background:#fff !important; color:var(--ua-ink);}
/* The native Streamlit toolbar floats above the content. Keep the masthead
   below its reserved height; otherwise top halves of nav labels get clipped. */
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1320px !important;
  padding-top: 4.55rem !important;
  padding-bottom: 3.1rem !important;
  overflow: visible !important;
}
[data-testid="stHeader"] {background:rgba(255,255,255,.97) !important;}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
  font-size:.955rem;
  color:var(--ua-ink);
  line-height:1.72;
}
[data-testid="stCaptionContainer"] p, .stCaptionContainer p, small {
  color:var(--ua-muted) !important; font-size:.81rem !important;
}
h1,h2,h3,h4 {
  font-family:var(--ua-heading) !important;
  color:var(--ua-ink) !important;
  letter-spacing:-.035em !important;
  overflow-wrap:normal;
  word-break:normal;
}
h2 {font-size:1.65rem !important;line-height:1.36 !important;font-weight:700 !important;}
h3 {font-size:1.22rem !important;line-height:1.4 !important;font-weight:650 !important;}
/* Fixed editorial masthead. An inner position:sticky element cannot remain
   pinned when its short Streamlit parent scrolls away. This attaches the
   keyed header to the viewport and reserves layout space below it. */
.st-key-ua_site_header {
  position: fixed !important;
  top: 3.45rem !important;  /* beneath Streamlit's native Deploy/menu toolbar */
  left: 50% !important;
  transform: translateX(-50%) !important;
  width: min(1320px, calc(100vw - 3rem)) !important;
  max-width: 1320px !important;
  box-sizing: border-box !important;
  z-index: 998 !important;
  background: rgba(255,255,255,.985) !important;
  padding: .45rem .65rem .55rem !important;
  border-bottom: 1px solid var(--ua-line);
  margin: 0 !important;
  overflow: visible !important;
  isolation: isolate;
}
/* Compensate for the fixed masthead without shifting content while scrolling. */
.block-container, [data-testid="stMainBlockContainer"] {
  padding-top: 10.2rem !important;
}
.st-key-ua_site_header [data-testid="stHorizontalBlock"],
.st-key-ua_site_header [data-testid="column"] {overflow:visible !important;}
.ua-brand {display:flex;align-items:center;gap:.54rem;min-height:2.75rem;}
.ua-leaf {width:30px;height:30px;flex:none;}
.ua-brand-wordmark {display:flex;flex-direction:column;align-items:flex-start;gap:.02rem;line-height:1.2;}
.ua-brand-wordmark strong {font-family:var(--ua-heading);color:var(--ua-ink);font-size:.99rem;font-weight:800;letter-spacing:-.06em;white-space:nowrap;}
.ua-brand-wordmark small {color:var(--ua-muted);font-family:var(--ua-body);font-size:.62rem !important;font-weight:500;letter-spacing:0;white-space:nowrap;}
.ua-header-status {display:flex;justify-content:flex-end;align-items:center;gap:.48rem;min-height:2.75rem;
  font-size:.69rem;font-weight:600;color:var(--ua-muted);white-space:nowrap;}
.ua-header-status b {font-weight:400;color:#A9B6AF;}
.ua-status-dot {width:7px;height:7px;flex:none;border-radius:50%;background:var(--ua-forest);}
.st-key-ua_site_header [data-testid="stButton"] button {
  display:flex!important;align-items:center!important;justify-content:center!important;
  width:100%!important;min-height:2.75rem!important;height:2.75rem!important;
  padding:.53rem .35rem!important;
  background:transparent!important;color:var(--ua-muted)!important;
  -webkit-text-fill-color:var(--ua-muted)!important;
  border:0!important;border-bottom:2px solid transparent!important;
  border-radius:0!important;box-shadow:none!important;
  font-size:.84rem!important;font-weight:550!important;
  white-space:nowrap!important;line-height:1.3!important;
  transition:background-color .14s ease,color .14s ease,border-color .14s ease;
}
.st-key-ua_site_header [data-testid="stButton"] button * {
  color:inherit!important;-webkit-text-fill-color:inherit!important;
}
.st-key-ua_site_header [data-testid="stButton"] button:hover {
  background:#F5F8F5!important;
  color:var(--ua-forest-deep)!important;
  -webkit-text-fill-color:var(--ua-forest-deep)!important;
  border-bottom-color:#BED0C3!important;
}
.st-key-ua_site_header [data-testid="stButton"] button:focus:not(:focus-visible) {
  outline:none!important;box-shadow:none!important;
}
.st-key-ua_site_header [data-testid="stButton"] button:focus-visible,
button:focus-visible, a:focus-visible {
  outline:2px solid #789E87!important;outline-offset:2px;
}
/* Custom heading uses a div with ARIA heading rather than Markdown H1.
   This avoids Streamlit auto-inserting a standalone hash/link anchor. */
.ua-hero {padding:.1rem 0 1.1rem;max-width:1090px;}
.ua-eyebrow {
  color:var(--ua-forest);font-size:.73rem;font-weight:750;
  letter-spacing:.12em;text-transform:uppercase;margin:0 0 .72rem;
}
.ua-hero-title {
  font-family:var(--ua-heading) !important;color:var(--ua-ink);
  font-size:clamp(2.2rem,3.1vw,3.25rem);
  font-weight:750;letter-spacing:-.048em;line-height:1.16;
  margin:0 0 .7rem;overflow-wrap:normal;
}
.ua-hero-title .ua-title-line {display:block;}
.ua-hero-title .ua-title-accent {color:var(--ua-forest);}
.ua-deck {
  max-width:760px;margin:0;
  color:var(--ua-muted) !important;font-size:.96rem;
  line-height:1.65;
}
/* The two-column report opening seen in the original visual mockups. */
.ua-lead-grid {display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,.75fr);
  gap:3.2rem;align-items:center;padding:1.1rem 0 1.55rem;
  border-bottom:1px solid var(--ua-line);margin-bottom:1.05rem;}
.ua-lead-grid .ua-hero {padding:0;max-width:100%;}
.ua-lead-grid .ua-title-line {white-space:normal!important;}
.ua-lead-grid .ua-hero-title {font-size:clamp(2.25rem,3.4vw,3.55rem);line-height:1.12;margin-bottom:.7rem;}
.ua-lead-aside {border-left:1px solid #C7D4CC;padding-left:2.1rem;min-height:130px;
  display:flex;flex-direction:column;justify-content:center;}
.ua-lead-aside strong {font-family:var(--ua-heading);font-size:clamp(2.75rem,4.4vw,4.5rem);
  letter-spacing:-.065em;line-height:1.05;color:var(--ua-ink);}
.ua-lead-aside strong span {font-family:var(--ua-body);font-size:.91rem;font-weight:500;letter-spacing:0;color:var(--ua-muted);}
.ua-lead-aside p {font-size:.84rem;color:var(--ua-muted);margin:.42rem 0 0;line-height:1.6;}
.ua-facts {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0;
  padding:1rem 0;border-bottom:1px solid var(--ua-line);margin:.35rem 0 1.3rem;}
.ua-fact {display:flex;align-items:flex-start;gap:.75rem;padding:.2rem 1.1rem .1rem 0;min-width:0;}
.ua-fact+.ua-fact {border-left:1px solid var(--ua-line);padding-left:1.15rem;}
.ua-fact-num {font-family:var(--ua-heading);font-size:1.38rem;line-height:1.15;
  font-weight:750;color:var(--ua-forest);letter-spacing:-.045em;}
.ua-fact-copy {display:flex;flex-direction:column;gap:.26rem;}
.ua-fact-copy strong {font-size:.83rem;font-weight:700;line-height:1.35;color:var(--ua-ink);}
.ua-fact-copy span {font-size:.76rem;line-height:1.45;color:var(--ua-muted);}
.ua-mini-eyebrow {color:var(--ua-forest);font-size:.73rem;font-weight:750;
  letter-spacing:.08em;text-transform:uppercase;margin:1rem 0 .48rem;}
.ua-aside-note {border-left:1px solid var(--ua-line);padding:.25rem 0 .45rem 1.25rem;
  margin:1.8rem 0 .75rem;}
.ua-aside-note h3 {font-size:1.09rem!important;line-height:1.4;margin:.2rem 0 .9rem;}
.ua-aside-note p {font-size:.86rem;line-height:1.75;color:var(--ua-muted);margin:0 0 .85rem;}
.ua-forecast-result {background:#EFF7F1;border:1px solid #D9E7DC;border-radius:7px;
  padding:1rem 1.2rem;margin-top:1.15rem;}
.ua-forecast-result .ua-result-kicker {font-size:.73rem;font-weight:700;color:var(--ua-muted);letter-spacing:.05em;}
.ua-forecast-result .ua-result-number {font-family:var(--ua-heading);font-size:2.65rem;
  font-weight:800;color:var(--ua-forest);letter-spacing:-.06em;line-height:1.4;}
.ua-forecast-result .ua-result-number small {font-family:var(--ua-body);font-size:.82rem;
  letter-spacing:0;font-weight:500;color:var(--ua-muted);}
.ua-forecast-result .ua-result-level {font-size:.86rem;color:var(--ua-ink);font-weight:650;}
.ua-section-rule {height:1px;background:var(--ua-line);margin:1.15rem 0;}
/* Inputs: modest radius, crisp borders, consistent green accents. */
[data-testid="stTextInput"] input, [data-testid="stSelectbox"] > div > div,
[data-testid="stDateInput"] input, [data-testid="stFileUploader"] {
  border-radius:5px !important;
}
[data-testid="stWidgetLabel"] p {font-size:.86rem !important;font-weight:600 !important;}
.stButton button,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {
  border-radius:5px !important;min-height:2.7rem;
  font-family:var(--ua-body) !important;
  font-size:.9rem !important;font-weight:650 !important;
  transition:background-color .15s ease,border-color .15s ease,color .15s ease;
}
.stButton button[kind="primary"],
[data-testid="stDownloadButton"] button[kind="primary"] {
  background:var(--ua-forest) !important;
  border:1px solid var(--ua-forest) !important;
  color:#FFF !important;
  -webkit-text-fill-color:#FFF !important;
}
.stButton button[kind="primary"] *,
[data-testid="stDownloadButton"] button[kind="primary"] * {
  color:#FFF !important;-webkit-text-fill-color:#FFF !important;
}
.stButton button[kind="primary"]:hover {
  background:var(--ua-forest-deep) !important;
  border-color:var(--ua-forest-deep) !important;
  color:#FFF !important;
}
.stButton button:disabled {opacity:.56;cursor:not-allowed;}
/* Two editorial choice groups intentionally use stable-key st.button widgets,
   not st.segmented_control's version-dependent red active/outline styles. */
.st-key-ua_prediction_mode_group {max-width: 372px !important;}
.st-key-ua_insights_split_group {max-width: 214px !important;}
.st-key-ua_prediction_mode_group [data-testid="stHorizontalBlock"],
.st-key-ua_insights_split_group [data-testid="stHorizontalBlock"] {
  gap: .25rem !important;
}
.st-key-ua_prediction_mode_group [data-testid="stButton"] button,
.st-key-ua_insights_split_group [data-testid="stButton"] button {
  min-height:2.38rem !important;
  height:2.38rem !important;
  padding:.48rem .85rem !important;
  border:0 !important;
  border-radius:5px !important;
  outline:none !important;
  box-shadow:none !important;
  background:#F1F4F1 !important;
  color:#41534A !important;
  -webkit-text-fill-color:#41534A !important;
  font-size:.86rem !important;
  font-weight:600 !important;
  white-space:nowrap !important;
}
.st-key-ua_prediction_mode_group [data-testid="stButton"] button *,
.st-key-ua_insights_split_group [data-testid="stButton"] button * {
  color:inherit !important;
  -webkit-text-fill-color:inherit !important;
}
.st-key-ua_prediction_mode_group [data-testid="stButton"] button:hover,
.st-key-ua_insights_split_group [data-testid="stButton"] button:hover {
  background:#E1E9E3 !important;
  color:var(--ua-forest-deep) !important;
  -webkit-text-fill-color:var(--ua-forest-deep) !important;
  border:0 !important;
}
.st-key-ua_prediction_mode_group [data-testid="stButton"] button:focus-visible,
.st-key-ua_insights_split_group [data-testid="stButton"] button:focus-visible {
  outline:2px solid #779B87 !important;
  outline-offset:2px !important;
}
/* Compact the four navigation links while leaving the brand and station status intact. */
.st-key-ua_site_header [data-testid="stHorizontalBlock"] {
  column-gap:.18rem !important;
}
.st-key-ua_site_header [data-testid="stButton"] button {
  padding-left:.12rem !important;
  padding-right:.12rem !important;
}
/* Display each feature as a separate table row, not seven very wide columns. */
.st-key-ua_features_fullwidth .ua-table-wrap {overflow-x:visible;}
.st-key-ua_features_fullwidth .ua-table {min-width:0; width:100%;}
.st-key-ua_features_fullwidth .ua-table th:last-child,
.st-key-ua_features_fullwidth .ua-table td:last-child {
  text-align:right;
  font-variant-numeric:tabular-nums;
}
.st-key-ua_features_fullwidth .ua-table td:first-child {
  overflow-wrap:anywhere;
  font-weight:550;
}
.stApp {--primary-color:#215B45;--primary-color-rgb:33,91,69;}
[data-testid="stRadio"] input[type="radio"],
[data-testid="stCheckbox"] input[type="checkbox"] {accent-color:var(--ua-forest)!important;}
[data-testid="stRadio"] [aria-checked="true"] svg,
[data-testid="stCheckbox"] [aria-checked="true"] svg {color:var(--ua-forest)!important;fill:var(--ua-forest)!important;}
/* Suppress motion on re-render; preserve accessible focus rings. */
@media (prefers-reduced-motion: reduce) {
  .st-key-ua_site_header button {transition:none!important;}
}
/* Lightweight data-report tables inspired by scientific publications. */
.ua-table-wrap {width:100%;overflow-x:auto;margin:.85rem 0 1.2rem;border-top:2px solid var(--ua-forest);}
.ua-table {border-collapse:collapse;min-width:460px;width:100%;table-layout:auto;
  font-family:var(--ua-body);font-size:.88rem;font-variant-numeric:tabular-nums;}
.ua-table thead th {
  background:#F7F9F6;color:var(--ua-muted);font-size:.71rem;font-weight:750;
  line-height:1.4;text-transform:uppercase;letter-spacing:.065em;
  padding:.87rem .9rem;text-align:left;border-bottom:1px solid var(--ua-line);
}
.ua-table tbody td {padding:.91rem .9rem;text-align:left;
  border-bottom:1px solid #E9EEEA;color:var(--ua-ink);line-height:1.55;}
.ua-table tbody tr:hover td {background:#F7FAF7;}
.ua-table td.is-number,.ua-table th.is-number {text-align:right;white-space:nowrap;}
.ua-table tbody td:first-child {font-weight:650;}
.ua-table-note {color:var(--ua-muted);font-size:.76rem;line-height:1.6;margin-top:.2rem;}
[data-testid="stMetric"] {border-top:1px solid var(--ua-line);padding-top:.95rem;}
[data-testid="stMetricValue"] {
  font-family:var(--ua-heading) !important;color:var(--ua-forest-deep) !important;
  font-weight:650 !important;font-size:clamp(1.8rem,2.4vw,2.35rem) !important;
  letter-spacing:-.04em;
}
[data-testid="stMetricLabel"] {color:var(--ua-muted);}
.ua-chart-heading {font-family:var(--ua-heading);color:var(--ua-ink);
  font-weight:700;font-size:1.07rem;line-height:1.4;letter-spacing:-.022em;
  margin:1rem 0 .28rem;}
.ua-footer {color:var(--ua-muted);border-top:1px solid var(--ua-line);
  margin-top:2.6rem;padding-top:1rem;font-size:.72rem;line-height:1.65;}
@media (max-width: 1120px) {
  .st-key-ua_site_header [data-testid="stHorizontalBlock"] {flex-wrap:wrap;row-gap:.14rem;}
  .st-key-ua_site_header [data-testid="column"] {flex:1 1 auto!important;min-width:max-content!important;}
  .st-key-ua_site_header [data-testid="column"]:first-child {flex-basis:100%!important;}
  .st-key-ua_site_header [data-testid="column"]:last-child {display:none!important;}
  .ua-lead-grid {gap:1.4rem;}
  .ua-lead-grid .ua-hero-title {font-size:clamp(2.15rem,4vw,3rem);}
}
@media (min-width:741px) and (max-width:1120px) {
  .block-container, [data-testid="stMainBlockContainer"] {padding-top:12rem!important;}
}
@media (min-width: 1121px) {
  .ua-hero-title .ua-title-line {white-space:nowrap;}
}
@media (max-width:740px) {
  .block-container,[data-testid="stMainBlockContainer"] {
    padding:12.2rem 1rem 2.1rem!important;
  }
  .st-key-ua_site_header {
    top:3.35rem!important;
    width:calc(100vw - 2rem)!important;
    padding:.45rem .5rem!important;
  }
  .st-key-ua_site_header [data-testid="stButton"] button {font-size:.76rem!important;}
  .ua-brand-wordmark strong {font-size:.91rem;}
  .ua-brand-wordmark small {font-size:.56rem!important;}
  .ua-lead-grid {grid-template-columns:1fr;gap:.65rem;padding:.45rem 0 .9rem;}
  .ua-lead-aside {min-height:0;padding:.5rem 0 .3rem;border-left:0;border-top:1px solid var(--ua-line);}
  .ua-lead-aside strong {font-size:2rem;}
  .ua-hero {padding:.35rem 0 1rem;}
  .ua-hero-title,.ua-lead-grid .ua-hero-title {font-size:clamp(1.9rem,7vw,2.55rem);line-height:1.18;}
  .ua-deck {font-size:.88rem;line-height:1.7;}
  .ua-facts {grid-template-columns:1fr;gap:.68rem;}
  .ua-fact+.ua-fact {border-left:0;padding-left:0;}
  .ua-table {min-width:420px;}
}
</style>
"""


def hero(kicker: str, first_line: str, second_line: str, description: str) -> None:
    """Accessible heading without Streamlit's autogenerated anchor-link row."""
    st.markdown(
        f'<section class="ua-hero">'
        f'<div class="ua-eyebrow">{escape(kicker)}</div>'
        f'<div class="ua-hero-title" role="heading" aria-level="1">'
        f'<span class="ua-title-line">{escape(first_line)}</span>'
        f'<span class="ua-title-line ua-title-accent">{escape(second_line)}</span>'
        f'</div><p class="ua-deck">{escape(description)}</p></section>',
        unsafe_allow_html=True,
    )


def active_nav_css(active_id: str) -> str:
    """Style stable navigation widget key without remounting the button."""
    if active_id not in {"overview", "exploration", "prediction", "insights"}:
        return ""
    selector = f".st-key-ua_site_header .st-key-ua_nav_{active_id} button"
    return (
        f"{selector}, {selector}:hover {{"
        "color:var(--ua-forest-deep)!important;"
        "-webkit-text-fill-color:var(--ua-forest-deep)!important;"
        "border-bottom-color:var(--ua-forest)!important;"
        "font-weight:750!important;}"
    )


def overview_hero() -> None:
    """Compact two-column lead from the agreed editorial reference."""
    st.markdown(
        '<section class="ua-lead-grid">'
        '<div class="ua-hero">'
        '<div class="ua-eyebrow">01 / URBAN AIR QUALITY</div>'
        '<div class="ua-hero-title" role="heading" aria-level="1">'
        '<span class="ua-title-line">Chất lượng không khí</span>'
        '<span class="ua-title-line ua-title-accent">đô thị.</span></div>'
        '<p class="ua-deck">Theo dõi biến động nồng độ bụi mịn PM2.5 từ dữ liệu quan trắc lịch sử tại trạm CMT8, TP. Hồ Chí Minh.</p>'
        '</div>'
        '<div class="ua-lead-aside">'
        '<strong>PM2.5 <span>— µg/m³</span></strong>'
        '<p>Đo và dự báo nồng độ bụi mịn theo giờ.<br />Một trạm quan trắc, không đại diện toàn thành phố.</p>'
        '</div></section>',
        unsafe_allow_html=True,
    )


def fact_strip(facts: list[tuple[str, str, str]]) -> None:
    """Exactly three factual stats, never invented insights."""
    parts = []
    for number, heading, description in facts[:3]:
        parts.append(
            f'<div class="ua-fact"><span class="ua-fact-num">{escape(number)}</span>'
            f'<div class="ua-fact-copy"><strong>{escape(heading)}</strong>'
            f'<span>{escape(description)}</span></div></div>'
        )
    st.markdown('<div class="ua-facts">' + ''.join(parts) + '</div>', unsafe_allow_html=True)


def aside_note(title: str, paragraphs: list[str]) -> None:
    content = ''.join(f'<p>{escape(p)}</p>' for p in paragraphs)
    st.markdown(
        '<aside class="ua-aside-note"><div class="ua-mini-eyebrow">Đọc dữ liệu</div>'
        f'<h3>{escape(title)}</h3>{content}</aside>', unsafe_allow_html=True,
    )


def editorial_table(frame: pd.DataFrame, caption: str | None = None) -> None:
    """Compact report-style table for already-small summary/metrics DataFrames.

    Interactive tables or large records should still use st.dataframe.
    """
    if frame.empty:
        st.info("Chưa có số liệu để hiển thị.")
        return
    columns = list(frame.columns)
    numeric = {col: pd.api.types.is_numeric_dtype(frame[col]) for col in columns}
    header = "".join(
        f'<th scope="col" class="{"is-number" if numeric[col] else ""}">{escape(str(col))}</th>'
        for col in columns
    )
    rows = []
    for values in frame.itertuples(index=False, name=None):
        cells = []
        for col, value in zip(columns, values):
            if pd.isna(value):
                shown = "—"
            elif isinstance(value, float):
                shown = f"{value:,.4f}"
            else:
                shown = str(value)
            cells.append(
                f'<td class="{"is-number" if numeric[col] else ""}">{escape(shown)}</td>'
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    note = f'<p class="ua-table-note">{escape(caption)}</p>' if caption else ""
    st.markdown(
        '<div class="ua-table-wrap"><table class="ua-table"><thead><tr>'
        + header + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>' + note,
        unsafe_allow_html=True,
    )


def show(fig: go.Figure, title: str | None = None, ytitle: str | None = None) -> None:
    """Color-normalized, readable Plotly charts."""
    for i, trace in enumerate(fig.data):
        picked = COLORS[i % len(COLORS)]
        if isinstance(trace, (go.Bar, go.Histogram)):
            trace.update(marker_color=picked)
        elif isinstance(trace, go.Scatter):
            if "lines" in (trace.mode or ""):
                trace.update(line_color=picked, line_width=2.25)
            if "markers" in (trace.mode or "") and (
                trace.marker.color is None or str(trace.marker.color).lower() in ("#636efa", "#1f77b4")
            ):
                trace.update(marker_color=picked)
    is_map = any(getattr(trace, "type", None) in ("scattermap", "scattermapbox") for trace in fig.data)
    fig.update_layout(
        template="plotly_white", title=None,
        height=350 if not is_map else 315,
        colorway=COLORS,
        margin=dict(l=14, r=14, t=22, b=42 if not is_map else 5),
        font=dict(family="Inter, Be Vietnam Pro, Segoe UI, Arial, sans-serif", color=INK, size=12),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
        yaxis_title=ytitle if not is_map else None,
        hoverlabel=dict(font=dict(family="Inter, Be Vietnam Pro, Segoe UI, Arial, sans-serif")),
    )
    if not is_map:
        fig.update_xaxes(showgrid=False, linecolor="#DCE4DE", ticks="outside", tickcolor="#DCE4DE")
        fig.update_yaxes(gridcolor="#E8EEE9", zerolinecolor="#DCE4DE", linecolor="#DCE4DE")
    if title:
        st.markdown(f'<div class="ua-chart-heading">{escape(title)}</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})


def series_chart(frame: pd.DataFrame, columns: dict[str, str]) -> go.Figure:
    from app.core import observed_values

    indexed = frame.set_index("datetime")
    grid = pd.date_range(indexed.index.min(), indexed.index.max(), freq="h")
    fig = go.Figure()
    for name, label in columns.items():
        if name in indexed:
            values = observed_values(indexed[name]).reindex(grid)
            fig.add_trace(go.Scatter(
                x=grid.tz_localize(None), y=values,
                name=label, mode="lines", connectgaps=False,
            ))
    fig.update_layout(xaxis_title="Giờ Việt Nam · UTC+7")
    return fig
