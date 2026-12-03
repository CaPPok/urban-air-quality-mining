"""Editorial, responsive visual system for Urban Air; no data or model I/O."""
from __future__ import annotations

from html import escape

import numpy as np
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
  --ua-page-width: 1480px;
  --ua-page-gutter: clamp(1rem, 3.25vw, 2.75rem);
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
  max-width: var(--ua-page-width) !important;
  width: calc(100% - var(--ua-page-gutter) - var(--ua-page-gutter)) !important;
  margin-inline: auto !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
  padding-top: 4.55rem !important;
  padding-bottom: 3.1rem !important;
  overflow: visible !important;
}
/* The app has its own fixed masthead. In demo mode hide Streamlit's
   redundant native chrome; client.toolbarMode=minimal handles Deploy. */
[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], #MainMenu {
  display:none !important;
}
[data-testid="stMain"] {background:#fff !important;}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
  font-size:.985rem;
  color:var(--ua-ink);
  line-height:1.72;
}
[data-testid="stCaptionContainer"] p, .stCaptionContainer p, small {
  color:#52655B !important; font-size:.91rem !important; font-weight:500 !important; line-height:1.6 !important;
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
  top: 0 !important;  /* native toolbar is hidden in presentation mode */
  left: 50% !important;
  transform: translateX(-50%) !important;
  width: min(var(--ua-page-width), calc(100vw - var(--ua-page-gutter) - var(--ua-page-gutter))) !important;
  max-width: var(--ua-page-width) !important;
  box-sizing: border-box !important;
  z-index: 998 !important;
  background: rgba(255,255,255,.985) !important;
  padding: .75rem 0 .7rem !important;
  border-bottom: 1px solid var(--ua-line);
  margin: 0 !important;
  overflow: visible !important;
  isolation: isolate;
}
/* Compensate for the fixed masthead without shifting content while scrolling. */
.block-container, [data-testid="stMainBlockContainer"] {
  padding-top: 7.55rem !important;
}
.st-key-ua_site_header [data-testid="stHorizontalBlock"],
.st-key-ua_site_header [data-testid="column"] {overflow:visible !important;}
.ua-brand {display:flex;align-items:center;gap:.54rem;min-height:2.75rem;}
.ua-leaf {width:30px;height:30px;flex:none;}
.ua-brand-wordmark {display:flex;flex-direction:column;align-items:flex-start;gap:.02rem;line-height:1.2;}
.ua-brand-wordmark strong {font-family:var(--ua-heading);color:var(--ua-ink);font-size:.99rem;font-weight:800;letter-spacing:-.06em;white-space:nowrap;}
.ua-brand-wordmark small {color:var(--ua-muted);font-family:var(--ua-body);font-size:.62rem !important;font-weight:500;letter-spacing:0;white-space:nowrap;}
.ua-header-status {display:flex;justify-content:flex-end;align-items:center;gap:.48rem;min-height:2.75rem;
  font-size:.8rem;font-weight:600;color:#53675C;white-space:nowrap;}
.ua-header-status b {font-weight:400;color:#84978B;}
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
  font-family:var(--ua-heading) !important;color:var(--ua-forest-deep);
  font-size:clamp(2.1rem,2.95vw,3.05rem);
  font-weight:750;letter-spacing:-.048em;line-height:1.16;
  margin:0 0 .7rem;overflow-wrap:normal;
}
/* Headline is a continuous sentence, rather than two forced lines. */
.ua-hero-title .ua-title-line {display:inline;}
.ua-hero-title .ua-title-accent {color:var(--ua-forest-deep);}
.ua-deck {
  max-width:840px;margin:0;
  color:#4F6258 !important;font-size:1rem;
  line-height:1.65;
}
/* The two-column report opening seen in the original visual mockups. */
.ua-lead-grid {display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,.75fr);
  gap:3.2rem;align-items:center;padding:1.1rem 0 1.55rem;
  border-bottom:1px solid var(--ua-line);margin-bottom:1.05rem;}
.ua-lead-grid .ua-hero {padding:0;max-width:100%;}
.ua-lead-grid .ua-title-line {white-space:inherit!important;}
/* The overview shares its hero row with the PM2.5 editorial aside. */
.ua-lead-grid .ua-hero-title {font-size:clamp(2rem,2.65vw,3.1rem);line-height:1.2;margin-bottom:.7rem;}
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
.st-key-ua_prediction_model_group {max-width: 690px !important;margin-bottom:1rem;}
.st-key-ua_prediction_model_group [data-testid="stHorizontalBlock"] {gap:.25rem !important;}
.st-key-ua_prediction_model_group [data-testid="stButton"] button {
  min-height:2.38rem!important;padding:.48rem .65rem!important;border:0!important;
  border-radius:5px!important;box-shadow:none!important;background:#EDF2EE!important;
  color:var(--ua-forest-deep)!important;font-size:.86rem!important;font-weight:600!important;
}
.st-key-ua_prediction_model_group [data-testid="stButton"] button:hover {background:#E1E9E3!important;}
.st-key-ua_prediction_model_group [data-testid="stButton"] button:focus-visible {
  outline:2px solid #779B87!important;outline-offset:2px!important;
}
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
  font-weight:700;font-size:1.11rem;line-height:1.4;letter-spacing:-.022em;
  margin:1rem 0 .28rem;}
.ua-footer {color:var(--ua-muted);border-top:1px solid var(--ua-line);
  margin-top:2.6rem;padding-top:1rem;font-size:.72rem;line-height:1.65;}
/* Gentle but legible metadata for station, date range and chart sources. */
.ua-record-meta {
  color:#4B6256 !important;
  font-size:.91rem !important;
  font-weight:550 !important;
  line-height:1.65 !important;
  font-variant-numeric:tabular-nums;
  margin:.3rem 0 .82rem;
}
.ua-hint {
  color:#52675D;
  font-size:.91rem;
  line-height:1.62;
  margin:.15rem 0 .65rem;
}
/* Quiet accordion headers: identical closed/open states, no surprise divider
   below the title when details are expanded. Scoped to prediction sections. */
:is(.st-key-ua_features_fullwidth, .st-key-ua_research_info,
    .st-key-ua_methodology, .st-key-ua_forecast_details) [data-testid="stExpander"],
:is(.st-key-ua_features_fullwidth, .st-key-ua_research_info,
    .st-key-ua_methodology, .st-key-ua_forecast_details) [data-testid="stExpander"] details {
  border:1px solid #E0E8E1!important;
  border-radius:11px!important;
  box-shadow:none!important;
  background:#fff!important;
  overflow:hidden!important;
}
:is(.st-key-ua_features_fullwidth, .st-key-ua_research_info,
    .st-key-ua_methodology, .st-key-ua_forecast_details) [data-testid="stExpander"] summary {
  background:#F3F7F3!important;
  padding:.91rem 1.1rem!important;
  border:0!important;
  border-radius:0!important;
  box-shadow:none!important;
  color:var(--ua-forest-deep)!important;
  font-weight:700!important;
  font-size:.98rem!important;
}
:is(.st-key-ua_features_fullwidth, .st-key-ua_research_info,
    .st-key-ua_methodology, .st-key-ua_forecast_details) [data-testid="stExpander"] summary:hover {
  background:#EAF2EB!important;
}
:is(.st-key-ua_features_fullwidth, .st-key-ua_research_info,
    .st-key-ua_methodology, .st-key-ua_forecast_details) [data-testid="stExpanderDetails"] {
  border:0!important;
  box-shadow:none!important;
  background:#fff!important;
  padding:.9rem 1.1rem 1rem!important;
}
:is(.st-key-ua_features_fullwidth, .st-key-ua_research_info,
    .st-key-ua_methodology, .st-key-ua_forecast_details) [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {
  background:transparent!important;
}
.st-key-ua_features_fullwidth .ua-table-wrap {
  border-top:0!important;overflow-x:visible;margin:.15rem 0 .55rem;
}
.st-key-ua_features_fullwidth .ua-table {min-width:0;width:100%;}
.st-key-ua_features_fullwidth .ua-table tbody td {font-size:.93rem;}
.st-key-ua_features_fullwidth .ua-table-note {font-size:.89rem;color:#52675D;}
/* Remove redundant full-width rules before the accordion groups. */
.ua-prediction-spacer {height:.65rem;}
.st-key-ua_features_fullwidth, .st-key-ua_research_info, .st-key-ua_methodology,
.st-key-ua_forecast_details {margin:.62rem 0!important;}

/* Summary table notes are readable, without repeating implementation details. */
.ua-table-note {font-size:.88rem;color:#52675D;}

@media (max-width: 1120px) {
  .st-key-ua_site_header [data-testid="stHorizontalBlock"] {flex-wrap:wrap;row-gap:.14rem;}
  .st-key-ua_site_header [data-testid="column"] {flex:1 1 auto!important;min-width:max-content!important;}
  .st-key-ua_site_header [data-testid="column"]:first-child {flex-basis:100%!important;}
  .st-key-ua_site_header [data-testid="column"]:last-child {display:none!important;}
  .ua-lead-grid {gap:1.4rem;}
  .ua-lead-grid .ua-hero-title {font-size:clamp(1.65rem,2.75vw,2.3rem);white-space:normal;}
}
@media (min-width:741px) and (max-width:1120px) {
  .block-container, [data-testid="stMainBlockContainer"] {padding-top:9.1rem!important;}
}
@media (min-width: 1121px) {
  .ua-hero-title {white-space:nowrap;}
  .ua-lead-grid .ua-hero-title {white-space:normal;}
}
@media (max-width:740px) {
  .block-container,[data-testid="stMainBlockContainer"] {
    padding:9.25rem 0 2.1rem!important;
    width:calc(100% - 2rem)!important;
  }
  .st-key-ua_site_header {
    top:0!important;
    width:calc(100vw - 2rem)!important;
    padding:.5rem 0!important;
  }
  .st-key-ua_site_header [data-testid="stButton"] button {font-size:.76rem!important;}
  .ua-brand-wordmark strong {font-size:.91rem;}
  .ua-brand-wordmark small {font-size:.56rem!important;}
  .ua-lead-grid {grid-template-columns:1fr;gap:.65rem;padding:.45rem 0 .9rem;}
  .ua-lead-aside {min-height:0;padding:.5rem 0 .3rem;border-left:0;border-top:1px solid var(--ua-line);}
  .ua-lead-aside strong {font-size:2rem;}
  .ua-hero {padding:.35rem 0 1rem;}
  .ua-hero-title,.ua-lead-grid .ua-hero-title {font-size:clamp(1.85rem,6.4vw,2.45rem);line-height:1.22;white-space:normal;}
  .ua-deck {font-size:.88rem;line-height:1.7;}
  .ua-facts {grid-template-columns:1fr;gap:.68rem;}
  .ua-fact+.ua-fact {border-left:0;padding-left:0;}
  .ua-table {min-width:420px;}
}

/* Prediction: one primary container, a few soft data surfaces, no hairline forest. */
.ua-results {
  margin:1.2rem 0 .78rem;
  padding:1.2rem 1.3rem 1.35rem;
  border:1px solid #DBE6DD;
  background:#fff;
  border-radius:13px;
}
.ua-result-heading {
  display:flex;align-items:end;justify-content:space-between;
  gap:1.2rem;margin:0 0 1.05rem;
}
.ua-result-heading h2 {
  margin:0!important;font-family:var(--ua-heading);font-size:1.38rem!important;
  font-weight:750!important;letter-spacing:-.03em!important;
  color:var(--ua-forest-deep)!important;
}
.ua-result-overline {font-size:.71rem;color:#527363;font-weight:750;
  letter-spacing:.08em;line-height:1.4;margin-bottom:.2rem;}
.ua-result-heading>span {font-size:.89rem;color:#53665A;font-weight:550;white-space:nowrap;}
.ua-result-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.75rem;}
.ua-result-grid-2 {grid-template-columns:repeat(2,minmax(0,1fr));}
.ua-result-stat {
  min-width:0;padding:1.1rem 1.15rem 1.05rem;
  background:#F4F8F5;border-radius:10px;
}
.ua-result-stat+.ua-result-stat {border-left:0;padding:1.1rem 1.15rem 1.05rem;}
.ua-result-actual {background:#F5F6F4;}
.ua-result-name {font-family:var(--ua-heading);font-size:.96rem;font-weight:750;
  color:var(--ua-ink);margin-bottom:.21rem;}
.ua-measure-label {font-size:.79rem;color:#597064;font-weight:550;margin-bottom:.65rem;}
.ua-result-value {
  font-family:var(--ua-heading);color:var(--ua-forest-deep);
  font-size:clamp(2.05rem,2.7vw,2.85rem);font-weight:800;
  letter-spacing:-.055em;line-height:1.2;font-variant-numeric:tabular-nums;
  white-space:nowrap;
}
.ua-result-value span {font-family:var(--ua-body);font-size:.81rem;font-weight:600;
  letter-spacing:0;color:#556B5D;margin-left:.3rem;}
.ua-result-actual .ua-result-value {color:#2C3730;}
.ua-result-secondary {font-size:.86rem;line-height:1.5;color:#506458;margin:.6rem 0 0!important;}
.ua-result-secondary strong {color:#22362B;font-weight:750;}
.ua-result-aqi {display:flex;flex-direction:column;gap:.34rem;margin-top:1rem;}
.ua-aqi-kicker {color:#4E6759;font-size:.79rem;font-weight:700;letter-spacing:.005em;}
.ua-aqi-inline {display:flex;align-items:center;gap:.55rem;flex-wrap:wrap;}
.ua-aqi-score {font-family:var(--ua-heading);font-size:1.75rem;line-height:1.2;
  color:var(--ua-forest-deep);font-weight:800;font-variant-numeric:tabular-nums;}
.ua-aqi-unavailable {font-size:.9rem;font-weight:650;color:#586C5E;}
.ua-research-fallback {display:flex;gap:.4rem;flex-wrap:wrap;align-items:center;
  color:#586A60;font-size:.8rem;margin-top:.15rem;}
/* Level pills use low-saturation hues with sufficient text contrast. */
.ua-level-chip {display:inline-flex;align-items:center;justify-content:center;
  border-radius:5px;padding:.25rem .55rem;font-family:var(--ua-body);
  font-size:.79rem;font-weight:750;line-height:1.4;white-space:nowrap;}
.ua-level-good {background:#E6F0E8;color:#2C6548;}
.ua-level-moderate {background:#F4F0DF;color:#755F24;}
.ua-level-poor {background:#F5EAD9;color:#845B2B;}
.ua-level-bad {background:#F3E6E1;color:#8E4D41;}
.ua-level-very-bad {background:#EFE9F1;color:#715A77;}
.ua-level-hazardous {background:#EDE5E9;color:#694C5E;}
.ua-level-neutral {background:#EAEEEB;color:#42544A;}
/* Advice is a separate soft section rather than a second band of lines. */
.ua-advice {
  border:0;border-radius:11px;background:#F7F9F7;
  padding:1.1rem 1.3rem 1.2rem;margin:.7rem 0 1rem;
}
.ua-advice>h3 {font-family:var(--ua-heading);font-size:1.16rem!important;
  font-weight:750!important;color:var(--ua-forest-deep)!important;margin:0 0 .75rem;}
.ua-advice-group+.ua-advice-group {margin-top:1.15rem;padding-top:0;border-top:0;}
.ua-advice-context {display:flex;align-items:center;gap:.5rem;flex-wrap:wrap;
  color:#4D6255;font-size:.84rem;font-weight:600;margin:0 0 .82rem;}
.ua-advice-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2rem;}
.ua-advice-grid h4 {font-family:var(--ua-body)!important;font-size:.85rem!important;
  font-weight:750!important;letter-spacing:0!important;margin:0 0 .34rem;color:var(--ua-ink)!important;}
.ua-advice-grid p {font-size:.94rem!important;line-height:1.68!important;
  color:#43584B!important;margin:0!important;}
/* Clear accessible reference table with no heavy green table top rule. */
.ua-aqi-table-wrap {width:100%;overflow-x:auto;margin:.05rem 0 .7rem;}
.ua-aqi-table {width:100%;min-width:520px;border-collapse:collapse;font-family:var(--ua-body);font-size:.91rem;}
.ua-aqi-table th {background:#F6F8F5;padding:.8rem .75rem;text-align:left;
  color:#506457;font-size:.77rem;letter-spacing:.02em;font-weight:750;}
.ua-aqi-table td {padding:.69rem .75rem;border-bottom:1px solid #E9EEEA;
  color:var(--ua-ink);line-height:1.45;font-variant-numeric:tabular-nums;}
.ua-aqi-table tr:last-child td {border-bottom:none;}
.ua-aqi-table td:first-child {font-weight:700;white-space:nowrap;}
.ua-aqi-footnote {font-size:.89rem!important;color:#4C6255!important;line-height:1.65!important;
  margin:.25rem 0 .5rem!important;}
.ua-aqi-footnote a {color:var(--ua-forest)!important;text-decoration:underline;}
/* Keep original metadata readable in both compact and expanded sections. */
[data-testid="stCaptionContainer"] p, .stCaptionContainer p, small {
  font-size:.92rem!important;line-height:1.62!important;color:#4B5E53!important;font-weight:500!important;
}
.ua-hint {font-size:.92rem!important;color:#4B5E53!important;line-height:1.66!important;}
.ua-table-note {font-size:.89rem!important;color:#506359!important;line-height:1.6;}
.ua-aside-note p {font-size:.91rem!important;color:#4B5E53!important;}
@media(max-width:1000px) {
  .ua-result-grid {grid-template-columns:repeat(2,minmax(0,1fr));}
  .ua-result-grid-3 .ua-result-actual {grid-column:1/-1;}
}
@media(max-width:680px) {
  .ua-results {padding:1.05rem .9rem;}
  .ua-result-heading {display:block;}
  .ua-result-heading>span {display:block;margin-top:.42rem;}
  .ua-result-grid,.ua-result-grid-2 {grid-template-columns:1fr;}
  .ua-result-grid-3 .ua-result-actual {grid-column:auto;}
  .ua-result-stat,.ua-result-stat+.ua-result-stat {padding:.95rem 1rem;}
  .ua-result-value {font-size:2.35rem;}
  .ua-advice {padding:1rem;}
  .ua-advice-grid {grid-template-columns:1fr;gap:1rem;}
  .ua-aqi-table {font-size:.85rem;}
}


/* Insights: align SHAP action with date/time fields and emphasize the
   numerical result without changing app-wide metrics or navigation. */
.st-key-ua_shap_run [data-testid="stButton"] button,
.st-key-ua_shap_run button {
  min-height:2.75rem !important;
  height:2.75rem !important;
  margin:0 !important;
}
.ua-shap-scorecard {
  display:grid;
  gap:.75rem;
  margin-top:1.15rem;
}
.ua-shap-scorecard-item {
  display:flex;
  flex-direction:column;
  gap:.35rem;
  padding:1.12rem 1.22rem;
  border-radius:11px;
  border:1px solid #DFE8E0;
  background:#F7F9F7;
  min-width:0;
}
.ua-shap-scorecard-predicted {
  background:#EFF6F0;
  border-color:#C8DCCF;
}
.ua-shap-scorecard-label {
  color:#425A4E;
  font-family:var(--ua-body);
  font-size:.94rem;
  font-weight:650;
  line-height:1.5;
}
.ua-shap-scorecard-number {
  display:flex;
  align-items:baseline;
  flex-wrap:wrap;
  gap:.42rem;
  font-family:var(--ua-heading);
  color:var(--ua-ink);
  font-size:clamp(2rem,3.2vw,2.75rem);
  line-height:1.17;
  font-weight:800;
  letter-spacing:-.047em;
  font-variant-numeric:tabular-nums;
}
.ua-shap-scorecard-predicted .ua-shap-scorecard-number {color:var(--ua-forest-deep);}
.ua-shap-scorecard-number small {
  color:#4C6257!important;
  font-family:var(--ua-body);
  font-size:.82rem!important;
  font-weight:600;
  letter-spacing:0;
  white-space:nowrap;
}
.ua-shap-scorecard-change {
  font-family:var(--ua-body);
  color:#345B46;
  font-size:.85rem;
  font-weight:650;
  line-height:1.55;
}
.ua-shap-scorecard-hint {
  margin:.3rem .12rem .1rem!important;
  color:#50645A!important;
  font-size:.88rem!important;
  line-height:1.65!important;
}
@media(max-width:740px) {
  .ua-shap-scorecard {margin-top:.1rem;}
  .ua-shap-scorecard-item {padding:.95rem 1.05rem;}
  .ua-shap-scorecard-number {font-size:2.05rem;}
}
</style>
"""


def hero(kicker: str, first_line: str, second_line: str, description: str) -> None:
    """Accessible heading without Streamlit's autogenerated anchor-link row."""
    st.markdown(
        f'<section class="ua-hero">'
        f'<div class="ua-eyebrow">{escape(kicker)}</div>'
        f'<div class="ua-hero-title" role="heading" aria-level="1">'
        f'<span class="ua-title-line">{escape(first_line)} </span>'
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
        '<span class="ua-title-line">Chất lượng không khí </span>'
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


def _numeric_bar_extent(fig: go.Figure, orientation: str) -> tuple[float, float] | None:
    """Return numeric bar bounds; ignore invalid values, never infer a histogram's bins."""
    batches = []
    for trace in fig.data:
        if not isinstance(trace, go.Bar):
            continue
        if (trace.orientation or "v") != orientation:
            continue
        raw = trace.x if orientation == "h" else trace.y
        if raw is None:
            continue
        try:
            numbers = np.asarray(raw, dtype=float).reshape(-1)
        except (ValueError, TypeError):
            continue
        numbers = numbers[np.isfinite(numbers)]
        if numbers.size:
            batches.append(numbers)
    if not batches:
        return None
    numbers = np.concatenate(batches)
    return float(numbers.min()), float(numbers.max())


def _bar_text(value: float, dense: bool = False) -> str:
    """Compact plot labels; numeric hover values still retain full precision."""
    if not np.isfinite(value):
        return ""
    if abs(value) < 1 and value != 0:
        digits = 4 if abs(value) < .01 else 3
        return f"{value:.{digits}f}"
    return f"{value:.1f}" if dense else f"{value:.2f}"


def show(fig: go.Figure, title: str | None = None, ytitle: str | None = None) -> None:
    """Show editorial Plotly charts with outside values and a true zero bar baseline.

    Applies to nonnegative column/bar charts only. Line plots, heatmaps and
    SHAP's separate signed bar chart retain their original coordinate scales.
    """
    is_map = any(getattr(trace, "type", None) in ("scattermap", "scattermapbox")
                 for trace in fig.data)
    bars = [trace for trace in fig.data if isinstance(trace, go.Bar)]
    columns = [t for t in bars if (t.orientation or "v") != "h"]
    rows = [t for t in bars if (t.orientation or "v") == "h"]
    has_histogram = any(isinstance(t, go.Histogram) for t in fig.data)
    legend_visible = (len(fig.data) > 1 and any(
        t.showlegend is not False and isinstance(t, (go.Bar, go.Scatter, go.Scattergl))
        for t in fig.data
    ))
    count = max((len(t.x) for t in columns if t.x is not None), default=0)
    is_many_columns = count > 12

    for i, trace in enumerate(fig.data):
        picked = COLORS[i % len(COLORS)]
        if isinstance(trace, go.Bar):
            horizontal = (trace.orientation or "v") == "h"
            raw = trace.x if horizontal else trace.y
            if raw is not None:
                try:
                    values = np.asarray(raw, dtype=float)
                    dense = len(values) > 12
                    labels = (list(trace.text) if trace.text is not None
                              else [_bar_text(float(v), dense) for v in values])
                    trace.update(text=labels, textposition="outside",
                                 textfont=dict(size=10 if dense else 12, color=INK),
                                 cliponaxis=False)
                except (TypeError, ValueError):
                    pass
            trace.update(marker_color=picked)
        elif isinstance(trace, go.Histogram):
            # Histograms with 40+ computed bins would be unreadable with every bin labelled.
            trace.update(marker_color=picked)
        elif isinstance(trace, (go.Scatter, go.Scattergl)):
            if "lines" in (trace.mode or ""):
                trace.update(line_color=picked, line_width=2.25)
            if "markers" in (trace.mode or "") and (
                trace.marker.color is None or str(trace.marker.color).lower() in ("#636efa", "#1f77b4")
            ):
                trace.update(marker_color=picked)

    # Leave enough *plot-area* headroom for text above the columns, rather
    # than moving the axis below 0 (the original visual bug).
    vertical_extent = _numeric_bar_extent(fig, "v") if columns else None
    horizontal_extent = _numeric_bar_extent(fig, "h") if rows else None
    tall_bars = bool(columns and count >= 5)
    fig.update_layout(
        template="plotly_white", title=None,
        height=(fig.layout.height or (405 if tall_bars else (380 if bars else 350))) if not is_map else 315,
        colorway=COLORS,
        margin=dict(l=18, r=66 if rows else 20,
                    t=85 if legend_visible else (46 if bars else 34),
                    b=100 if tall_bars and not is_many_columns else (58 if bars else (42 if not is_map else 5))),
        font=dict(family="Inter, Be Vietnam Pro, Segoe UI, Arial, sans-serif", color=INK, size=12),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", x=0, xanchor="left", y=1.04,
                    yanchor="bottom", title_text="", bgcolor="rgba(0,0,0,0)"),
        yaxis_title=ytitle if not is_map else None,
        hoverlabel=dict(font=dict(family="Inter, Be Vietnam Pro, Segoe UI, Arial, sans-serif")),
    )
    if not is_map:
        fig.update_xaxes(showgrid=False, linecolor="#DCE4DE", ticks="outside", tickcolor="#DCE4DE")
        fig.update_yaxes(gridcolor="#E8EEE9", zerolinecolor="#B6C9BE", linecolor="#DCE4DE")
        if vertical_extent is not None:
            low, high = vertical_extent
            if low >= 0:
                # When Plotly/Streamlit draws the x-axis border separately from
                # the y=0 gridline, users see an apparent gap under the bars.
                # Force the vertical data range to start at 0, hide the redundant
                # x-axis border, then draw ONE baseline at the data origin.
                headroom = max(high * .20, .10 if high <= 1 else .5)
                fig.update_yaxes(range=[0, high + headroom], autorange=False,
                                 rangemode="normal", zeroline=False)
                fig.update_xaxes(showline=False, ticks="")
                fig.add_shape(
                    type="line", xref="paper", yref="y",
                    x0=0, x1=1, y0=0, y1=0,
                    line=dict(color="#C7D3CA", width=1),
                    layer="above",
                )
            elif high <= 0:
                fig.update_yaxes(range=[low * 1.15, 0], zeroline=True)
            else:
                # Signed values must keep zero inside the plot.
                fig.update_yaxes(range=[low * 1.15, high * 1.20], zeroline=True)
        elif has_histogram:
            # Histograms with browser-computed bins have no numeric y trace.
            fig.update_yaxes(rangemode="tozero", zeroline=False)
        elif all(isinstance(t, (go.Scatter, go.Scattergl)) for t in fig.data) and fig.data:
            # Keep one clean y=0 reference for nonnegative time-series/scatter
            # instead of Plotly's separate axis border below that reference.
            observed = []
            for trace in fig.data:
                if trace.y is None:
                    continue
                try:
                    vals = np.asarray(trace.y, dtype=float)
                    observed.extend(vals[np.isfinite(vals)].tolist())
                except (TypeError, ValueError):
                    pass
            if observed and min(observed) >= 0:
                maximum = max(observed)
                fig.update_yaxes(range=[0, maximum * 1.08 if maximum > 0 else 1],
                                 autorange=False, zeroline=False)
                fig.update_xaxes(showline=False, ticks="")
                fig.add_shape(type="line", xref="paper", yref="y",
                              x0=0, x1=1, y0=0, y1=0,
                              line=dict(color="#C7D3CA", width=1), layer="above")
        if horizontal_extent is not None:
            low, high = horizontal_extent
            if low >= 0:
                fig.update_xaxes(range=[0, high * 1.22 if high > 0 else 1],
                                 rangemode="tozero", zeroline=False)
            elif high <= 0:
                fig.update_xaxes(range=[low * 1.22, 0], zeroline=True)
            else:
                fig.update_xaxes(range=[low * 1.20, high * 1.20], zeroline=True)
    if title:
        st.markdown(f'<div class="ua-chart-heading">{escape(title)}</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})


def distribution_histogram_chart(values: pd.Series, bins: int = 28) -> go.Figure:
    """Observed-PM2.5 histogram with readable counts for meaningful bins.

    Bin frequencies are calculated explicitly so the Plotly renderer can place
    text above bars; data and total frequencies are unchanged by the display.
    """
    sample = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    sample = sample[np.isfinite(sample)]
    fig = go.Figure()
    if sample.size == 0:
        return fig
    counts, edges = np.histogram(sample, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    widths = np.diff(edges)
    label_threshold = max(int(counts.max() * .075), 1)
    fig.add_trace(go.Bar(
        x=centers, y=counts, width=widths,
        marker=dict(color=GREEN, line=dict(width=0)),
        text=[f"{count:,}" if count >= label_threshold else ""
              for count in counts],
        textposition="outside", cliponaxis=False,
        customdata=np.column_stack((edges[:-1], edges[1:])),
        hovertemplate="PM2.5: %{customdata[0]:.1f}–%{customdata[1]:.1f} µg/m³"
                      "<br>Số quan trắc: %{y:,}<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(xaxis_title="PM2.5 · µg/m³", bargap=0)
    return fig


def feature_importance_chart(frame: pd.DataFrame) -> go.Figure:
    """Normalized XGBoost checkpoint importances with clear Vietnamese labels.

    Preserve checkpoint scores in the source DataFrame. The chart expresses
    their relative shares (not forecast accuracy, causality, or SHAP effects).
    """
    if frame.empty:
        return go.Figure()
    ordered = frame.sort_values("Importance", ascending=True).copy()
    raw = pd.to_numeric(ordered["Importance"], errors="coerce").to_numpy(float)
    total = float(np.nansum(raw))
    if not np.isfinite(raw).all() or np.any(raw < 0) or total <= 0:
        raise ValueError("Feature importance không hợp lệ hoặc tổng bằng 0.")
    shares = raw / total * 100
    labels = [SHAP_LABELS.get(name, name) for name in ordered["Feature"]]
    fig = go.Figure(go.Bar(
        x=shares, y=labels, orientation="h",
        text=[f"{value:.1f}%" for value in shares],
        textposition="outside", cliponaxis=False,
        customdata=np.asarray(list(zip(ordered["Feature"].astype(str), raw)), dtype=object),
        hovertemplate="%{customdata[0]}<br>Tầm quan trọng: %{x:.2f}%"
                      "<br>Giá trị từ checkpoint: %{customdata[1]:.4f}<extra></extra>",
        marker_color=GREEN, showlegend=False,
    ))
    fig.update_layout(xaxis_title="Tầm quan trọng tương đối (%)",
                      margin=dict(l=18, r=105, t=30, b=55))
    fig.update_xaxes(ticksuffix="%")
    return fig


def confusion_matrix_chart(matrix: pd.DataFrame) -> go.Figure:
    """Show integer count in each real confusion-matrix cell, with contrast."""
    data = matrix.to_numpy(dtype=float)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Ma trận nhầm lẫn chứa số mẫu không hợp lệ.")
    maximum = float(data.max()) if data.size else 0
    plot_maximum = max(maximum, 1)
    xs, ys = list(matrix.columns), list(matrix.index)
    fig = go.Figure(go.Heatmap(
        z=data, x=xs, y=ys,
        colorscale=[[0, "#F4F8EC"], [1, GREEN]], zmin=0, zmax=plot_maximum,
        colorbar=dict(title="Số mẫu"), xgap=2, ygap=2,
        hoverongaps=False,
        hovertemplate="Thật: %{y}<br>Dự đoán: %{x}<br>Số mẫu: %{z:,.0f}<extra></extra>",
    ))
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            val = data[row, col]
            fig.add_annotation(
                x=x, y=y, text=f"{val:,.0f}", showarrow=False,
                font=dict(size=13, color="#FFFFFF" if val / plot_maximum > .55
                          else "#20352B"),
            )
    fig.update_xaxes(title="Nhãn dự đoán", tickangle=0)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=max(360, 60 * len(ys) + 130))
    return fig


SHAP_LABELS = {
    "pm2_5_ug_m3_input_causal": "PM2.5 hiện tại",
    "pm2_5_rolling24h_mean": "PM2.5 trung bình 24 giờ",
    "temperature_c_input_causal": "Nhiệt độ",
    "hour_sin": "Giờ (sin)",
    "hour_cos": "Giờ (cos)",
    "month_sin": "Tháng (sin)",
    "month_cos": "Tháng (cos)",
}


def shap_contribution_chart(frame: pd.DataFrame) -> go.Figure:
    """Local TreeSHAP values (µg/m³), with direction encoded by color."""
    ordered = frame.assign(abs_shap=frame["SHAP"].abs()).sort_values("abs_shap")
    values = ordered["SHAP"].to_numpy(float)
    fig = go.Figure(go.Bar(
        x=values,
        y=[SHAP_LABELS.get(name, name) for name in ordered["Feature"]],
        orientation="h",
        marker=dict(color=[GREEN if v >= 0 else OCHRE for v in values]),
        text=[f"{v:+.2f}" for v in values],
        textposition="outside",
        cliponaxis=False,
        customdata=ordered[["Feature", "Value"]].to_numpy(),
        hovertemplate=("%{customdata[0]}<br>Giá trị đầu vào: %{customdata[1]:.4f}"
                       "<br>Đóng góp SHAP: %{x:+.3f} µg/m³<extra></extra>"),
    ))
    fig.update_layout(
        template="plotly_white",
        height=385,
        margin=dict(l=14, r=44, t=15, b=50),
        font=dict(family="Inter, Be Vietnam Pro, Segoe UI, Arial, sans-serif", color=INK, size=13),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis_title="Đóng góp vào dự báo PM2.5 (µg/m³)",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8EEE9", zeroline=True,
                     zerolinecolor="#81978A", zerolinewidth=1.3)
    fig.update_yaxes(showgrid=False, categoryorder="array",
                     categoryarray=list(ordered["Feature"].map(SHAP_LABELS).fillna(ordered["Feature"])))
    return fig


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


def temporal_heatmap_chart(table: pd.DataFrame, annotate: bool = False) -> go.Figure:
    """Gray missing cells stay distinct from measured zero; no gap filling."""
    import numpy as np
    labels = np.array([["Thiếu dữ liệu" if pd.isna(value) else f"{value:.2f} µg/m³"
                        for value in row] for row in table.to_numpy()])
    # Background trace provides hover on missing cells; foreground skips NaNs.
    fig = go.Figure(go.Heatmap(
        z=np.zeros(table.shape), x=list(table.columns), y=list(table.index),
        colorscale=[[0, "#E8EEE9"], [1, "#E8EEE9"]], showscale=False,
        customdata=labels, hovertemplate="Ngày %{y} · %{x}:00<br>%{customdata}<extra></extra>",
    ))
    fig.add_trace(go.Heatmap(
        z=table.to_numpy(), x=list(table.columns), y=list(table.index),
        colorscale=[[0, "#F4F8EC"], [.35, "#A2C5A3"], [.7, GREEN], [1, "#AD713E"]],
        colorbar=dict(title="µg/m³"), hoverongaps=False,
        hovertemplate="Ngày %{y} · %{x}:00<br>PM2.5 %{z:.2f} µg/m³<extra></extra>",
    ))
    if annotate and table.shape[0] <= 14:
        # An annotation per cell is useful for short windows only; longer
        # months would bury the actual heatmap under hundreds of numbers.
        valid_values = table.to_numpy(dtype=float)
        upper = float(np.nanmax(valid_values)) if np.isfinite(valid_values).any() else 0
        for row, day in enumerate(table.index):
            for col, hour in enumerate(table.columns):
                value = valid_values[row, col]
                if not np.isfinite(value):
                    continue
                fig.add_annotation(
                    x=hour, y=day, text=str(round(float(value))), showarrow=False,
                    font=dict(size=10, color="#FFFFFF" if upper > 0 and value / upper > .64
                              else "#1B3A2A"),
                )
    fig.update_xaxes(title="Giờ Việt Nam · UTC+7", tickmode="linear", dtick=1)
    fig.update_yaxes(type="category", autorange="reversed")
    fig.update_layout(height=max(350, min(680, 115 + 25 * len(table.index))))
    return fig
