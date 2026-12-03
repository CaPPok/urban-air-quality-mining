"""Four runtime pages. Data and checkpoints load only when needed."""
from html import escape
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.core import (FEATURES, MODELING_LOCATION, PM25,
                      ValidationError, actual_next_hour, eligible_origins,
                      local_timestamp, observed_values, parse_feature_csv,
                      predict_checked, replay_features, segment_coordinates,
                      warning_level)
from app.presentation import (GREEN, editorial_table, hero, series_chart, show,
                              overview_hero, fact_strip, aside_note, temporal_heatmap_chart,
                              shap_contribution_chart, distribution_histogram_chart,
                              feature_importance_chart, confusion_matrix_chart)
from app.runtime import (DATA_PATH, METRICS_PATH, MODEL_PATH, file_version,
                         read_metrics, read_model, read_observations,
                         LSTM_PATH, LSTM_CONFIG_PATH, SCALER_X_PATH, SCALER_Y_PATH,
                         CLASSIFICATION_PATH, CONFUSION_PATH, read_lstm,
                         read_classification, read_confusion)
from app.analytics import temporal_heatmap, confusion_table, CM_COLUMNS
from app.aqi import SOURCE as AQI_SOURCE, GUIDANCE, CONCENTRATION, INDEX
from app.comparison import selected_models, run_forecasts
from app.aqi_display import interpolation_interval, level_class



# Short labels are used only on chart axes; the full model names remain in
# the reports/tables, with full text on hover for the classification chart.
MODEL_AXIS_LABELS = {
    "Persistence Baseline": "Persistence",
    "Ridge Baseline": "Ridge",
    "Random Forest Regressor": "Random Forest",
    "XGBoost Regressor": "XGBoost",
    "LSTM Regressor": "LSTM",
    "Majority Class Baseline": "Majority",
    "Persistence Baseline -> AQI Mapping": "Persistence · Map",
    "Ridge Baseline -> AQI Mapping": "Ridge · Map",
    "Random Forest Regressor -> AQI Mapping": "RF · Map",
    "XGBoost Regressor -> AQI Mapping": "XGB · Map",
    "LSTM Regressor -> AQI Mapping": "LSTM · Map",
    "Random Forest Classifier (balanced)": "RF · Classifier",
    "XGBoost Classifier": "XGB · Classifier",
}


def _short_model_axis(frame: pd.DataFrame) -> pd.DataFrame:
    """Non-destructive model labels for plots; report metrics are unchanged."""
    return frame.assign(Model_Axis=frame["Model"].map(
        lambda name: MODEL_AXIS_LABELS.get(name, name)))


def _set_editorial_choice(state_key: str, value: str) -> None:
    # Called before Streamlit's single automatic rerun; no explicit st.rerun().
    st.session_state[state_key] = value


def editorial_choice(label: str, options: tuple[tuple[str, str], ...], state_key: str) -> str:
    """Compact two-option selector using stable-key buttons (no red segmented widget)."""
    values = [value for value, _ in options]
    if st.session_state.get(state_key) not in values:
        st.session_state[state_key] = values[0]
    selected = st.session_state[state_key]

    # Use stable semantic button keys and CSS class names; no button type swaps.
    with st.container(key=f"{state_key}_group"):
        cols = st.columns(len(options), gap="small")
        for col, (value, short_key) in zip(cols, options):
            with col:
                st.button(
                    value,
                    key=f"{state_key}_{short_key}",
                    type="secondary",
                    width="stretch",
                    on_click=_set_editorial_choice,
                    args=(state_key, value),
                )

    active_key = next(short_key for value, short_key in options if value == selected)
    selector = f".st-key-{state_key}_group .st-key-{state_key}_{active_key} button"
    # Isolated to the actual selected button. Overrides default secondary styles
    # with the same palette on first render, hover, and keyboard focus.
    st.markdown(
        "<style>"
        f"{selector}, {selector}:hover, {selector}:focus {{"
        "background:#215B45 !important;"
        "color:#FFFFFF !important;"
        "-webkit-text-fill-color:#FFFFFF !important;"
        "border:0 !important;box-shadow:none !important;font-weight:700 !important;}"
        f"{selector} *, {selector}:hover *, {selector}:focus * {{"
        "color:#FFFFFF !important;-webkit-text-fill-color:#FFFFFF !important;}"
        "</style>",
        unsafe_allow_html=True,
    )
    return selected

def load(kind):
    if kind == "lstm":
        try:
            versions = tuple(file_version(path) for path in (LSTM_PATH, LSTM_CONFIG_PATH, SCALER_X_PATH, SCALER_Y_PATH))
            return read_lstm(versions)
        except FileNotFoundError:
            st.info("LSTM chưa sẵn sàng: cần lstm_regressor.pt, lstm_config.json, scaler_x.joblib và scaler_y.joblib trong artifacts/models/.")
        except ImportError:
            st.info("LSTM cần PyTorch, joblib và scikit-learn trong môi trường chạy ứng dụng. XGBoost vẫn dùng độc lập.")
        except Exception as exc:
            st.warning(f"Không thể dùng LSTM: {exc}")
        return None
    path, reader = {"data":(DATA_PATH,read_observations),
                    "model":(MODEL_PATH,read_model),
                    "metrics":(METRICS_PATH,read_metrics),
                    "classification":(CLASSIFICATION_PATH,read_classification),
                    "confusion":(CONFUSION_PATH,read_confusion)}[kind]
    try:
        return reader(str(path),file_version(path))
    except FileNotFoundError:
        message = f"Chưa có file: {path.relative_to(path.parents[2])}. Cung cấp file hiện có rồi tải lại trang."
        (st.info if kind in ("classification", "confusion") else st.warning)(message)
    except ImportError:
        st.error("Thiếu thư viện runtime. Cài dependencies trong app/requirements.txt.")
    except Exception as exc:
        st.error(f"Không thể dùng {path.name}: {exc}")
    return None


def select_segment(data, key, modeling_only=False):
    if modeling_only:
        data = data.loc[data.location == MODELING_LOCATION]
    if data.empty:
        st.info("Không có segment phù hợp.")
        return None
    groups = list(data.groupby(["location","location_segment_id"],sort=True).groups)
    selected = st.selectbox("Vị trí / segment", groups,
                            format_func=lambda x:f"{x[0]} · {x[1]}",key=key)
    segment = data.loc[(data.location == selected[0]) & (data.location_segment_id == selected[1])]
    st.markdown(
        f'<p class="ua-record-meta">{len(segment):,} bản ghi &nbsp;·&nbsp; '
        f'{segment.datetime.min():%d/%m/%Y %H:%M} — '
        f'{segment.datetime.max():%d/%m/%Y %H:%M} &nbsp;·&nbsp; UTC+7</p>',
        unsafe_allow_html=True,
    )
    return segment


def date_window(segment, key):
    first,last = segment.datetime.min().date(),segment.datetime.max().date()
    dates = st.date_input("Khoảng quan sát",value=(first,last),min_value=first,max_value=last,key=key)
    if not isinstance(dates,(tuple,list)) or len(dates)!=2:
        st.info("Chọn đủ ngày bắt đầu và kết thúc.")
        return None
    selected = segment.loc[(segment.datetime.dt.date>=dates[0]) & (segment.datetime.dt.date<=dates[1])]
    if selected.empty:
        st.info("Khoảng ngày này không có quan trắc.")
        return None
    return selected


def overview():
    overview_hero()
    data = load("data")
    if data is None:
        return

    st.caption(f"Dữ liệu lịch sử · Bản ghi mới nhất trong dataset: {data.datetime.max():%d/%m/%Y %H:%M} · UTC+7")

    # Side-by-side filters keep the first chart within the initial viewport.
    filter_left, filter_right = st.columns([1.1, 1], gap="large")
    with filter_left:
        segment = select_segment(data, "overview_segment")
    if segment is None:
        return
    with filter_right:
        frame = date_window(segment, "overview_dates")
    if frame is None:
        return

    raw = observed_values(frame[PM25])
    count = int(raw.count())
    total = len(frame)
    mean_text = f"{raw.mean():.1f} µg/m³" if count else "Chưa có số đo hợp lệ"
    peak_text = f"{raw.max():.1f} µg/m³" if count else "Chưa có số đo hợp lệ"
    fact_strip([
        ("01", "PM2.5 trung bình", mean_text),
        ("02", "Giá trị cao nhất", peak_text),
        ("03", "Số đo hợp lệ", f"{count:,} / {total:,} bản ghi"),
    ])

    chart_col, explanation_col = st.columns([1.8, .78], gap="large")
    with chart_col:
        show(series_chart(frame, {PM25: "PM2.5 quan trắc"}),
             "Diễn biến nồng độ PM2.5", "µg/m³")
        st.caption("Đường biểu diễn ngắt tại giờ thiếu. Chỉ dùng số đo thực, không thay bằng dữ liệu được điền thiếu.")
    with explanation_col:
        aside_note("Những biến động cần chú ý", [
            f"Khoảng đang chọn có {count:,} quan trắc PM2.5 hợp lệ trên {total:,} bản ghi.",
            "Các biến động trong biểu đồ mô tả một segment của trạm CMT8, không phải diễn biến đồng thời của toàn TP. Hồ Chí Minh.",
        ])

    st.markdown('<div class="ua-section-rule"></div>', unsafe_allow_html=True)
    map_col, note_col = st.columns([1.55, .95], gap="large")
    with map_col:
        st.subheader("Vị trí trạm quan trắc")
        coords = segment_coordinates(segment)
        if coords is None:
            st.info("Segment thiếu tọa độ hợp lệ hoặc có nhiều tọa độ; không vẽ vị trí để tránh gán sai.")
        else:
            lat, lon = coords
            fig = go.Figure(go.Scattermap(
                lat=[lat], lon=[lon], mode="markers",
                marker=dict(size=16, color=GREEN),
                text=[str(segment.location_segment_id.iloc[0])],
                hovertemplate="CMT8 · Segment %{text}<extra></extra>",
            ))
            fig.update_layout(map=dict(style="carto-positron", center=dict(lat=lat, lon=lon), zoom=12))
            show(fig)
            st.caption(f"Tọa độ segment đang chọn: {lat:.5f}, {lon:.5f}. Bản đồ nền cần Internet.")
    with note_col:
        aside_note("Giới hạn không gian", [
            "Bản đồ chỉ đánh dấu vị trí quan trắc CMT8. Một điểm đo không đủ để suy ra phân bố ô nhiễm trên toàn thành phố.",
            "Các dự báo trong ứng dụng là mô phỏng hồi cứu từ dữ liệu lịch sử, không phải quan trắc trực tiếp.",
        ])


def exploration():
    hero("02 / DATA EXPLORATION", "Khám phá dữ liệu,", "hiểu bối cảnh.",
         "Tách số đo thật khỏi giá trị điền nhân quả để thấy điều mô hình thực sự được cung cấp.")
    data=load("data")
    if data is None:return
    segment=select_segment(data,"explore_segment")
    if segment is None:return
    frame=date_window(segment,"explore_dates")
    if frame is None:return
    st.subheader("Khoảng trống & giá trị điền")
    summary=[]
    for raw,filled,label in [(PM25,FEATURES[0],"PM2.5"),("temperature_c",FEATURES[2],"Nhiệt độ")]:
        if raw in frame:
            a=observed_values(frame[raw],raw==PM25)
            b=observed_values(frame[filled],raw==PM25) if filled in frame else pd.Series(np.nan,index=frame.index)
            summary.append({"Biến":label,"Raw hợp lệ":int(a.count()),"Raw thiếu/không hợp lệ":int(a.isna().sum()),"Được điền khi raw thiếu":int((a.isna()&b.notna()).sum()),"Causal còn thiếu":int(b.isna().sum())})
    editorial_table(pd.DataFrame(summary), caption="Thống kê trong khoảng ngày đang chọn, theo segment hiện tại.")
    missing_hours=len(pd.date_range(frame.datetime.min(),frame.datetime.max(),freq="h"))-len(frame)
    st.caption(f"Có {missing_hours:,} giờ không có hàng dữ liệu trong khoảng từ bản ghi đầu đến cuối. Bảng trên chỉ đếm các hàng hiện có.")
    show(series_chart(frame,{PM25:"Raw",FEATURES[0]:"Causal input",FEATURES[1]:"Rolling 24 giờ"}),"Raw, causal và lịch sử 24 giờ","µg/m³")
    st.subheader("Phân bố PM2.5 theo ngày và giờ")
    months = sorted(frame.datetime.dt.strftime("%Y-%m").unique())
    month = st.selectbox("Tháng trong khoảng đang chọn", months, index=len(months)-1, key="ua_heatmap_month")
    heat_frame = frame.loc[frame.datetime.dt.strftime("%Y-%m") == month]
    chosen_dates = st.session_state["explore_dates"]
    month_start = pd.Timestamp(month + "-01")
    start_day = max(chosen_dates[0], month_start.date())
    end_day = min(chosen_dates[1], (month_start + pd.offsets.MonthEnd(0)).date())
    heat_table = temporal_heatmap(heat_frame, start_day, end_day)
    annotate_heatmap = st.checkbox("Hiện số đo trong các ô (tối đa 14 ngày)",
                                    key="ua_heatmap_show_values", value=False)
    if annotate_heatmap and len(heat_table) > 14:
        st.caption("Chọn khoảng tối đa 14 ngày để xem số trong từng ô; trong khoảng dài, rê chuột để đọc giá trị.")
    show(temporal_heatmap_chart(heat_table, annotate=annotate_heatmap), ytitle="Ngày")
    st.caption("Heatmap thời gian dùng PM2.5 raw. Ô xám: thiếu/không hợp lệ; không thay bằng 0 hay causal forward-fill. Mỗi lần xem tối đa một tháng.")
    valid=frame.assign(pm=observed_values(frame[PM25])).dropna(subset=["pm"])
    if not valid.empty:
        show(distribution_histogram_chart(valid["pm"]), "Phân bố quan trắc", "Số quan trắc")
        hourly=valid.assign(hour=valid.datetime.dt.hour).groupby("hour").pm.agg(["mean","count"]).reset_index()
        show(px.bar(hourly,x="hour",y="mean",hover_data=["count"],labels={"hour":"Giờ Việt Nam","mean":"PM2.5 trung bình"}),"Chu kỳ trong ngày","µg/m³")
        if "temperature_c" in valid:
            paired=valid.assign(temperature_c=observed_values(valid.temperature_c,False)).dropna(subset=["temperature_c"])
            scatter_fig = px.scatter(
                paired, x="temperature_c", y="pm", opacity=.24,
                labels={"temperature_c":"Nhiệt độ · °C", "pm":"PM2.5 · µg/m³"},
                render_mode="webgl" if len(paired) > 1000 else "svg",
            )
            scatter_fig.update_traces(marker=dict(size=5, color=GREEN),
                                      hovertemplate="Nhiệt độ: %{x:.1f} °C"
                                                    "<br>PM2.5: %{y:.2f} µg/m³<extra></extra>")
            show(scatter_fig, "Nhiệt độ và PM2.5 · Mối tương quan")
            st.caption("Biểu đồ cho thấy hai biến thay đổi cùng nhau như thế nào; không khẳng định nhiệt độ là nguyên nhân gây ô nhiễm.")
    st.subheader("Bảy features, một hợp đồng đầu vào")
    st.code("\n".join(f"{i+1}. {name}" for i,name in enumerate(FEATURES)),language=None)
    st.write("PM2.5 và nhiệt độ causal: chỉ điền tiến tối đa 2 giờ trong cùng segment. Rolling: trung bình PM2.5 raw từ t−23h đến t, tối thiểu 18 số đo hợp lệ. XGBoost nhận trực tiếp 7 features, không qua scaler.")
    st.code("hour_sin/cos = sin/cos(2π × hour / 24)\nmonth_sin/cos = sin/cos(2π × (month − 1) / 12)",language=None)


def research_notice() -> None:
    """Compact VN-AQI breakpoints table; research labels remain unchanged."""
    # Seven interpolation intervals, not six independent instant-PM2.5 labels.
    # The displayed AQI level is determined from the rounded AQI score, so
    # an EXACT endpoint can still belong to the preceding AQI level.
    interval_levels = (
        "Tốt", "Trung bình", "Kém", "Xấu", "Rất xấu", "Nguy hại", "Nguy hại"
    )
    rows = []
    for i, label in enumerate(interval_levels):
        c_low, c_high = CONCENTRATION[i : i + 2]
        a_low, a_high = INDEX[i : i + 2]
        rows.append(
            '<tr>'
            f'<td>{c_low:g} – {c_high:g}</td>'
            f'<td>{a_low} – {a_high}</td>'
            f'<td><span class="ua-level-chip ua-level-{level_class(label)}">'
            f'{escape(label)}</span></td>'
            '</tr>'
        )
    with st.container(key="ua_research_info"):
        with st.expander("Thang cảnh báo & quy đổi VN-AQI", expanded=False):
            st.markdown(
                '<div class="ua-aqi-table-wrap"><table class="ua-aqi-table">'
                '<thead><tr>'
                '<th>PM2.5 sau NowCast (µg/m³)</th>'
                '<th>Điểm VN-AQI tại các mốc</th>'
                '<th>Mức chất lượng không khí</th>'
                '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="ua-aqi-footnote">'
                'Đây là các <strong>mốc nội suy</strong>, không phải phép phân loại trực tiếp một số đo giờ. '
                'Mức cảnh báo thực tế được xác định theo <strong>điểm AQI sau khi làm tròn</strong>; '
                'AQI tối đa 500. '
                f'<a href="{escape(AQI_SOURCE, quote=True)}" target="_blank" rel="noopener noreferrer">'
                'Quyết định 1459/QĐ-TCMT</a>.'
                '</p>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Trong Modeling, các lớp phân loại dùng ngưỡng PM2.5 tức thời "
                "25/50/80/150/250 µg/m³; bảng trên dùng để giải thích AQI PM2.5 "
                "ước tính theo NowCast. Hai kết quả không phải một."
            )


def _render_forecast_outcome(forecast) -> None:
    """One summary card for 1/2 models and observation; advice is shown once."""
    predictions = list(forecast.predictions.items())
    if not predictions:
        return

    tiles = []
    advice = {}
    for model_name, value in predictions:
        estimated = forecast.aqi.get(model_name)
        if estimated is not None:
            aqi_info = (
                '<div class="ua-result-aqi">'
                '<span class="ua-aqi-kicker">VN-AQI · PM2.5 ước tính</span>'
                '<div class="ua-aqi-inline">'
                f'<strong class="ua-aqi-score">{estimated.value}</strong>'
                f'<span class="ua-level-chip ua-level-{level_class(estimated.level)}">'
                f'{escape(estimated.level)}</span>'
                '</div></div>'
            )
            advice_level = estimated.level
            advice_basis = "VN-AQI PM2.5 ước tính"
        else:
            research_level = warning_level(value)
            aqi_info = (
                '<div class="ua-result-aqi ua-result-aqi-missing">'
                '<span class="ua-aqi-kicker">VN-AQI · PM2.5 ước tính</span>'
                '<span class="ua-aqi-unavailable">Chưa đủ dữ liệu tính AQI</span>'
                '<div class="ua-research-fallback">'
                '<span>Mức PM2.5 theo nghiên cứu</span>'
                f'<span class="ua-level-chip ua-level-{level_class(research_level.label)}">'
                f'{escape(research_level.label)}</span>'
                '</div></div>'
            )
            advice_level = research_level.label
            advice_basis = "ngưỡng PM2.5 nghiên cứu (không phải VN-AQI)"

        error_text = (
            f'Sai số tuyệt đối <strong>{abs(forecast.actual - value):.2f} µg/m³</strong>'
            if forecast.actual is not None else "Chưa có số đo để đối chiếu"
        )
        tiles.append(
            '<article class="ua-result-stat">'
            f'<div class="ua-result-name">{escape(model_name)}</div>'
            '<div class="ua-measure-label">PM2.5 dự báo · giờ t+1</div>'
            f'<div class="ua-result-value">{value:.2f}<span>µg/m³</span></div>'
            f'<p class="ua-result-secondary">{error_text}</p>'
            f'{aqi_info}'
            '</article>'
        )
        advice.setdefault((advice_level, advice_basis), []).append(model_name)

    actual_text = f"{forecast.actual:.2f}" if forecast.actual is not None else "—"
    actual_unit = "<span>µg/m³</span>" if forecast.actual is not None else ""
    actual_note = "Số đo để đối chiếu" if forecast.actual is not None else "Chưa có số đo tại giờ dự báo"
    tiles.append(
        '<article class="ua-result-stat ua-result-actual">'
        '<div class="ua-result-name">Quan trắc thực tế</div>'
        '<div class="ua-measure-label">PM2.5 tại giờ t+1</div>'
        f'<div class="ua-result-value">{actual_text}{actual_unit}</div>'
        f'<p class="ua-result-secondary">{actual_note}</p>'
        '</article>'
    )
    st.markdown(
        '<section class="ua-results" aria-label="Kết quả dự báo">'
        '<div class="ua-result-heading">'
        '<div><div class="ua-result-overline">PHÂN TÍCH MỘT GIỜ DỰ BÁO</div>'
        '<h2>Kết quả dự báo PM2.5</h2></div>'
        f'<span>{forecast.target:%d/%m/%Y %H:%M} · UTC+7</span>'
        '</div>'
        f'<div class="ua-result-grid ua-result-grid-{len(tiles)}">'
        + ''.join(tiles) + '</div></section>',
        unsafe_allow_html=True,
    )

    guidance_blocks = []
    for (level, basis), model_names in advice.items():
        general, sensitive = GUIDANCE[level]
        if len(advice) == 1:
            context = f'<span class="ua-level-chip ua-level-{level_class(level)}">{escape(level)}</span>'
            context += f'<span>{escape(basis)}</span>'
        else:
            context = f'<span class="ua-level-chip ua-level-{level_class(level)}">{escape(level)}</span>'
            context += f'<span>{escape(" / ".join(model_names))} · {escape(basis)}</span>'
        guidance_blocks.append(
            '<div class="ua-advice-group">'
            f'<div class="ua-advice-context">{context}</div>'
            '<div class="ua-advice-grid">'
            '<div><h4>Sinh hoạt thường ngày</h4>'
            f'<p>{escape(general)}</p></div>'
            '<div><h4>Nhóm nhạy cảm</h4>'
            f'<p>{escape(sensitive)}</p></div>'
            '</div></div>'
        )
    st.markdown(
        '<section class="ua-advice" aria-label="Khuyến nghị sức khỏe">'
        '<h3>Khuyến nghị sức khỏe</h3>'
        + ''.join(guidance_blocks)
        + '</section>',
        unsafe_allow_html=True,
    )

    with st.container(key="ua_forecast_details"):
        with st.expander("Cách tính VN-AQI PM2.5 cho lần dự báo", expanded=False):
            st.markdown(
                "**Quy trình:** PM2.5 dự báo tại t+1 → NowCast (12 giờ) → "
                "nội suy theo bảng VN-AQI → phân mức và khuyến nghị."
            )
            if any(forecast.aqi.get(name) is not None for name, _ in predictions):
                st.latex(
                    r"AQI_{PM_{2.5}} = "
                    r"\frac{I_{cao}-I_{thấp}}{BP_{cao}-BP_{thấp}}"
                    r"\left(C_{NowCast}-BP_{thấp}\right)+I_{thấp}"
                )
            for model_name, value in predictions:
                estimated = forecast.aqi.get(model_name)
                if estimated is None:
                    reason = forecast.aqi_errors.get(model_name, "Không đủ dữ liệu quan trắc gần nhất.")
                    st.write(f"**{model_name}:** Chưa tính được VN-AQI — {reason}")
                    continue
                bounds = interpolation_interval(estimated.nowcast, CONCENTRATION, INDEX)
                st.write(
                    f"**{model_name}:** PM2.5 dự báo **{value:.2f} µg/m³** → "
                    f"NowCast **{estimated.nowcast:.2f} µg/m³** "
                    f"({estimated.valid_hours}/12 giờ hợp lệ, bao gồm giờ dự báo)."
                )
                if bounds is None:
                    st.write(f"NowCast đạt từ {CONCENTRATION[-1]} µg/m³; chỉ số VN-AQI được giới hạn ở **500**.")
                else:
                    c0, c1, i0, i1 = bounds
                    st.write(
                        f"Nội suy giữa mốc **{c0:g}–{c1:g} µg/m³** "
                        f"(AQI **{i0}–{i1}**) → "
                        f"**AQI {estimated.value} · {estimated.level}** (làm tròn số nguyên)."
                    )
            st.caption(
                "Đây là AQI giờ ước tính riêng cho PM2.5, không phải VN-AQI "
                "tổng hợp chính thức. Quan trắc t+1 chỉ để đối chiếu. "
                f"[Phương pháp VN-AQI]({AQI_SOURCE})."
            )


def historical(handles):
    data = load("data")
    if data is None:
        return

    left_col, right_col = st.columns([1.55, 1], gap="large")
    with right_col:
        st.markdown('<div class="ua-mini-eyebrow">Thiết lập dự báo</div>', unsafe_allow_html=True)
        segment = select_segment(data, "predict_segment", True)
        if segment is None:
            return
        candidates = eligible_origins(segment)
        if candidates.empty:
            st.info("Không có thời điểm chứa đủ 7 features hữu hạn.")
            return
        days = sorted(candidates.datetime.dt.date.unique())
        day = st.selectbox("Ngày hồi cứu", days, index=len(days) - 1,
                           format_func=lambda d: d.strftime("%d/%m/%Y"))
        origins = candidates.loc[candidates.datetime.dt.date == day, "datetime"].tolist()
        origin = st.selectbox("Thời điểm t · UTC+7", origins,
                              format_func=lambda t: t.strftime("%H:%M"))
        try:
            x = replay_features(segment, origin)
        except ValidationError as exc:
            x = None
            st.caption(f"Đầu vào tại t chưa hợp lệ: {exc}")
        st.markdown(
            f'<p class="ua-record-meta">Dự báo cho '
            f'{origin + pd.Timedelta(hours=1):%d/%m/%Y %H:%M} · UTC+7</p>',
            unsafe_allow_html=True,
        )
        forecast = None
        if st.button("Chạy dự báo PM2.5 t+1", disabled=not any(h is not None for h in handles.values()),
                     type="primary", width="stretch"):
            forecast = run_forecasts(segment, origin, handles)

        if forecast is not None:
            for name, message in forecast.errors.items():
                st.info(f"{name}: {message}")


    with left_col:
        st.markdown('<div class="ua-mini-eyebrow">Dữ liệu lịch sử & dự báo</div>', unsafe_allow_html=True)
        past = segment.loc[
            (segment.datetime <= origin)
            & (segment.datetime >= origin - pd.Timedelta(hours=23))
        ]
        fig = series_chart(past, {PM25: "Quan trắc PM2.5 đến t"})
        if forecast is not None:
            target = forecast.target.tz_localize(None)
            for name, value in forecast.predictions.items():
                fig.add_trace(go.Scatter(
                    x=[target], y=[value], mode="markers", name=f"{name} · t+1",
                    marker=dict(size=14, symbol="diamond" if name == "XGBoost" else "square",
                                color=GREEN if name == "XGBoost" else "#AD713E"),
                ))
            if forecast.actual is not None:
                fig.add_trace(go.Scatter(
                    x=[target], y=[forecast.actual], mode="markers", name="Quan trắc thật t+1",
                    marker=dict(size=12, symbol="circle-open"),
                ))
        show(fig, "Diễn biến PM2.5 gần thời điểm dự báo", "µg/m³")
        st.markdown('<p class="ua-hint">Nguồn: quan trắc PM2.5 tại trạm CMT8 · Giờ Việt Nam (UTC+7).</p>', unsafe_allow_html=True)

    if forecast is not None and forecast.predictions:
        _render_forecast_outcome(forecast)

    # Full-width row BELOW both the chart and the prediction settings.
    # A compact vertical feature/value table avoids horizontal scrolling.
    st.markdown('<div class="ua-prediction-spacer"></div>', unsafe_allow_html=True)
    with st.container(key="ua_features_fullwidth"):
        with st.expander("7 đặc trưng tại t", expanded=True):
            if x is not None:
                feature_rows = pd.DataFrame({
                    "Đặc trưng": list(FEATURES),
                    "Giá trị": [f"{float(x.iloc[0][name]):.6f}" for name in FEATURES],
                })
                editorial_table(feature_rows, caption=f"Thời điểm đầu vào: {origin:%d/%m/%Y %H:%M} · UTC+7")
            else:
                st.info("Chưa xác minh được features tại t.")
            if "LSTM" in handles:
                st.markdown('<p class="ua-hint">LSTM sử dụng sáu mốc giờ liên tục đến thời điểm đã chọn.</p>', unsafe_allow_html=True)


def batch(model):
    st.write("Tải CSV UTF-8 gồm đúng tên 7 features. Các cột phụ không được đưa vào model. Giới hạn 10 MB / 50.000 hàng.")
    st.code(",".join(FEATURES),language=None)
    with st.expander("Yêu cầu dữ liệu CSV", expanded=False):
        st.write("Có thể thêm datetime có múi giờ để kiểm tra đặc trưng thời gian. "
                 "Không có datetime thì không thể đối chiếu tháng thực tế. "
                 "Nhiệt độ âm được phép; PM2.5 âm bị từ chối.")
    upload=st.file_uploader("CSV features",type=["csv"])
    if upload is None:return
    try:
        original,x=parse_feature_csv(upload.getvalue())
    except ValidationError as exc:
        st.error(str(exc));return
    st.write(f"{len(x):,} hàng hợp lệ về schema.")
    st.dataframe(x.head(20),hide_index=True,width="stretch")
    consent=st.checkbox("Tôi xác nhận features dùng cùng đơn vị, vị trí huấn luyện và công thức causal/rolling; mỗi hàng chỉ dùng thông tin đến t.")
    # The required user confirmation remains visible; technical details are
    # available under the CSV requirements section rather than repeated here.
    if not st.button("Dự báo CSV",disabled=model is None or not consent,type="primary"):return
    try:
        values=predict_checked(model,x)
        result=x.reset_index(drop=True).copy()
        result.insert(0,"input_row",np.arange(1,len(result)+1))
        if "datetime" in original:
            stamps=[local_timestamp(v) for v in original.datetime]
            result["origin_datetime"]=[v.isoformat() for v in stamps]
            result["target_datetime"]=[(v+pd.Timedelta(hours=1)).isoformat() for v in stamps]
        result["predicted_pm2_5_ug_m3"]=values
        result["research_level"]=[warning_level(v).label for v in values]
        st.dataframe(result.head(100),hide_index=True,width="stretch")
        st.markdown('<p class="ua-hint">Hiển thị 100 dòng đầu; file tải xuống chứa toàn bộ dự báo.</p>', unsafe_allow_html=True)
        st.download_button("Tải kết quả CSV",result.to_csv(index=False).encode("utf-8-sig"),"pm25_predictions.csv","text/csv")
    except ValidationError as exc:st.error(str(exc))


def prediction():
    hero("03 / PREDICTION & WARNING", "Dự báo PM2.5", "và cảnh báo.",
         "Dự báo PM2.5 giờ kế tiếp, so sánh hai mô hình và xem khuyến nghị sức khỏe tại trạm CMT8.")

    # The mode and model selectors share one toolbar row beneath the hero.
    # Keeping mode at the top-right of a two-column hero left a large, empty
    # region between it and the historical forecast settings below.
    model_col, mode_col = st.columns([1.55, 1], gap="large")
    with mode_col:
        st.markdown('<div class="ua-mini-eyebrow">Chế độ dự báo</div>', unsafe_allow_html=True)
        mode = editorial_choice(
            "Chế độ dự báo",
            (("Historical replay", "replay"), ("CSV batch", "csv")),
            "ua_prediction_mode",
        )

    if mode == "Historical replay":
        with model_col:
            st.markdown('<div class="ua-mini-eyebrow">Mô hình dự báo</div>', unsafe_allow_html=True)
            model_mode = editorial_choice(
                "Mô hình", (("XGBoost", "xgb"), ("LSTM", "lstm"), ("So sánh hai mô hình", "compare")),
                "ua_prediction_model",
            )
        handles = {name: load("model" if name == "XGBoost" else "lstm") for name in selected_models(model_mode)}
        xgb = handles.get("XGBoost")
        if xgb is not None and not xgb.named_features:
            st.warning("Checkpoint XGBoost không lưu tên features; cần đối chiếu provenance thứ tự 7 cột.")
        historical(handles)
    else:
        with model_col:
            st.markdown('<div class="ua-mini-eyebrow">Mô hình dự báo</div>', unsafe_allow_html=True)
            st.markdown('<p class="ua-hint">XGBoost · Dự báo theo tệp CSV</p>', unsafe_allow_html=True)
        model = load("model")
        if model is not None and not model.named_features:
            st.warning("Checkpoint XGBoost không lưu tên features; cần đối chiếu provenance thứ tự 7 cột.")
        batch(model)
    research_notice()
    with st.container(key="ua_methodology"):
        with st.expander("Phương pháp tính & giới hạn dữ liệu", expanded=False):
            st.markdown(
                "**Dự báo:** XGBoost sử dụng 7 đặc trưng tại thời điểm được chọn. "
                "LSTM dùng 6 giờ liên tục cùng trạm, với các bộ chuẩn hóa đã huấn luyện. "
                "Việc xem lại dữ liệu lịch sử giúp minh họa và đối chiếu dự báo, "
                "không thay thế phép đánh giá độc lập trên tập kiểm thử."
            )
            st.markdown(
                f"**AQI PM2.5 ước tính:** Tính theo NowCast của 12 giờ gần nhất, "
                f"bao gồm dự báo t+1 và số đo đến t; "
                f"tham chiếu [Quyết định 1459/QĐ-TCMT]({AQI_SOURCE}). "
                "Các giờ thiếu không được coi là số đo bằng 0. "
                "Đây là AQI riêng của thông số PM2.5, không phải chỉ số AQI tổng hợp chính thức."
            )
            st.markdown(
                "**Giới hạn:** Dữ liệu thuộc trạm CMT8 và không đại diện cho toàn thành phố. "
                "Dữ liệu chưa đủ để khẳng định chất lượng QA/QC theo tiêu chuẩn công bố. "
                "Quy trình suy luận LSTM kiểm tra giờ liên tục, nhưng không thay đổi quá trình huấn luyện trước đó. "
                "Các khuyến nghị sức khỏe mang tính thông tin chung."
            )
            st.markdown("**Chi tiết kỹ thuật**")
            st.write(
                "LSTM nhận tensor 6 × 7, scaler X transform và scaler Y inverse_transform; "
                "không fit lại. Giới hạn về cửa sổ training cũ cần được kiểm chứng riêng."
            )
            st.write(
                "NowCast: cửa sổ gồm dự báo t+1 và quan trắc thật từ t đến t−10h, "
                "yêu cầu số quan trắc hợp lệ theo hướng dẫn. "
                "Bỏ giờ thiếu khỏi tử và mẫu; xử lý trường hợp toàn số 0; "
                "AQI làm tròn theo quy tắc của phương pháp."
            )


def insights():
    hero("04 / MODEL INSIGHTS", "Hiệu năng mô hình,", "có bằng chứng.",
         "So sánh kết quả dự báo và khám phá vai trò của các đặc trưng trong từng mô hình.")
    metrics = load("metrics")
    if metrics is not None:
        c1, c2 = st.columns([.8, 1.2], gap="large")
        with c1:
            split = editorial_choice(
                "Tập đánh giá", (("Val", "val"), ("Test", "test")),
                "ua_insights_split",
            )
        with c2:
            metric = st.selectbox("Chỉ số", ["RMSE", "MAE", "R2"],
                                  format_func=lambda m: "R²" if m == "R2" else m)
        chart_col, interpretation_col = st.columns([1.75, .85], gap="large")
        with chart_col:
            label = "R²" if metric == "R2" else metric
            chart_frame = _short_model_axis(metrics)
            fig = px.bar(chart_frame, x="Model_Axis", y=f"{split}_{metric}",
                         custom_data=["Model"],
                         labels={"Model_Axis": "Mô hình", f"{split}_{metric}": label})
            fig.update_traces(hovertemplate="%{customdata[0]}<br>" +
                              f"{label}: %{{y:.4f}}<extra></extra>")
            fig.update_xaxes(tickangle=-20)
            show(fig, f"So sánh mô hình · {split} · {label}",
                 "µg/m³" if metric != "R2" else "R²")
        with interpretation_col:
            aside_note("Đọc chỉ số đánh giá", [
                "RMSE và MAE càng nhỏ càng tốt. R² càng cao càng tốt và có thể âm.",
                "LSTM có thể sử dụng số lượng mẫu khác các mô hình dạng bảng; không kết luận thứ hạng chỉ từ một biểu đồ.",
            ])
        metric_columns = {"Model": "Mô hình"}
        metric_columns.update({f"{part}_{name}": f"{part} · {('R²' if name == 'R2' else name)}"
                               for part in ("Val", "Test") for name in ("RMSE", "MAE", "R2")})
        editorial_table(metrics.rename(columns=metric_columns),
                        caption="Nguồn: kết quả đánh giá trên tập Validation và Test của dự án.")

    st.subheader("XGBoost sử dụng features như thế nào?")
    model = load("model")
    if model is not None:
        if not model.named_features:
            st.warning("Checkpoint không có tên features để xác minh thứ tự; không vẽ importance theo tên.")
        else:
            try:
                importance = model.importance()
                show(feature_importance_chart(importance),
                     "Tầm quan trọng đặc trưng · XGBoost")
                st.markdown(
                    '<p class="ua-hint">Tỷ lệ thể hiện độ quan trọng tương đối của '
                    'các đặc trưng trong mô hình XGBoost (không phải độ chính xác). '
                    'Biểu đồ mô tả toàn bộ mô hình; SHAP bên dưới giải thích một dự báo cụ thể.</p>',
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Không đọc được feature importance: {exc}")
    _shap_insights(model)

    with st.expander("Phương pháp và giới hạn đánh giá", expanded=False):
        st.markdown(
            "Các chỉ số được đọc từ kết quả đánh giá đã lưu, không huấn luyện lại. "
            "LSTM có thể được đánh giá trên tập mẫu khác các mô hình dạng bảng; "
            "vì vậy cần thận trọng khi so sánh thứ hạng. "
            "LSTM đã có dự báo hồi cứu, nhưng kiểm tra chuỗi tại inference không khắc phục sai lệch trong quá trình training cũ."
        )
    classification_insights()


def _shap_insights(model) -> None:
    """Explain a model prediction at a user-selected historical origin."""
    st.subheader("Điều gì ảnh hưởng đến một dự báo?")
    st.markdown(
        '<p class="ua-hint">Chọn một giờ quan trắc để xem bảy đặc trưng đẩy dự báo '
        'PM2.5 lên hoặc xuống so với giá trị nền của XGBoost.</p>',
        unsafe_allow_html=True,
    )
    if model is None:
        return
    if not model.named_features:
        st.info("Checkpoint XGBoost thiếu tên đặc trưng nên chưa thể giải thích từng đóng góp.")
        return
    data = load("data")
    if data is None:
        return
    relevant = data.loc[data.location == MODELING_LOCATION]
    if relevant.empty:
        st.info("Chưa có dữ liệu tại vị trí mà mô hình được huấn luyện.")
        return
    # Model was trained at one segment. A segment chooser remains available
    # if more than one segment is eventually present at this same location.
    if relevant.location_segment_id.nunique() > 1:
        segment = select_segment(relevant, "shap_segment", modeling_only=True)
        if segment is None:
            return
    else:
        segment = relevant

    available = eligible_origins(segment)
    if available.empty:
        st.info("Không tìm thấy thời điểm có đủ bảy đặc trưng đầu vào.")
        return
    # Bottom alignment keeps the action button on the SAME baseline as the two
    # selectbox controls, without brittle blank Markdown margins or spacer text.
    chosen_day_col, chosen_time_col, run_col = st.columns(
        [1.15, 1.15, .85], gap="medium", vertical_alignment="bottom"
    )
    with chosen_day_col:
        days = sorted(available.datetime.dt.date.unique())
        day = st.selectbox("Ngày quan trắc", days, index=len(days)-1,
                           format_func=lambda d: d.strftime("%d/%m/%Y"), key="ua_shap_day")
    with chosen_time_col:
        origins = available.loc[available.datetime.dt.date == day, "datetime"].tolist()
        origin = st.selectbox("Giờ quan trắc · UTC+7", origins,
                              format_func=lambda ts: ts.strftime("%H:%M"), key="ua_shap_origin")
    with run_col:
        run_explain = st.button("Giải thích dự báo", key="ua_shap_run",
                                type="primary", width="stretch")
    if not run_explain:
        return
    try:
        row = replay_features(segment, origin)
        explanation = model.explain(row)
    except (ValidationError, ValueError) as exc:
        st.info(f"Không thể giải thích tại thời điểm này: {exc}")
        return
    except Exception:
        st.warning("Chưa thể giải thích dự báo. Hãy kiểm tra dữ liệu và checkpoint XGBoost.")
        return

    st.markdown(
        f'<p class="ua-record-meta">Dự báo cho '
        f'{origin + pd.Timedelta(hours=1):%d/%m/%Y %H:%M} · UTC+7</p>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.7, .8], gap="large")
    with left:
        st.markdown('<div class="ua-chart-heading">Đóng góp SHAP của từng đặc trưng</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(shap_contribution_chart(explanation.contributions), width="stretch",
                        config={"displaylogo": False, "responsive": True})
    with right:
        # A small editorial scorecard is more legible than compact st.metric
        # values. It is scoped to this Insights section, not to other pages.
        net_change = explanation.predicted_pm25 - explanation.baseline_pm25
        st.markdown(
            '<div class="ua-shap-scorecard">'
            '<div class="ua-shap-scorecard-item ua-shap-scorecard-base">'
            '<span class="ua-shap-scorecard-label">Giá trị nền</span>'
            f'<span class="ua-shap-scorecard-number">{explanation.baseline_pm25:.2f}'
            '<small>µg/m³</small></span>'
            '</div>'
            '<div class="ua-shap-scorecard-item ua-shap-scorecard-predicted">'
            '<span class="ua-shap-scorecard-label">PM2.5 dự báo · t+1</span>'
            f'<span class="ua-shap-scorecard-number">{explanation.predicted_pm25:.2f}'
            '<small>µg/m³</small></span>'
            f'<span class="ua-shap-scorecard-change">'
            f'{net_change:+.2f} µg/m³ so với giá trị nền</span>'
            '</div>'
            '<p class="ua-shap-scorecard-hint">Thanh xanh làm tăng dự báo, '
            'thanh nâu làm giảm. Tổng đóng góp cộng với giá trị nền '
            'bằng kết quả dự báo.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with st.expander("SHAP là gì?", expanded=False):
        st.write(
            "SHAP ước lượng mức đóng góp của từng đặc trưng đối với một dự báo "
            "so với giá trị nền của XGBoost. Giá trị SHAP dương làm dự báo tăng, "
            "giá trị âm làm dự báo giảm. Đây là cách giải thích mô hình, "
            "không phải bằng chứng về nguyên nhân gây ô nhiễm."
        )
    with st.expander("Xem bảy đóng góp SHAP", expanded=False):
        details = explanation.contributions.rename(columns={
            "Feature": "Đặc trưng", "Value": "Giá trị đầu vào",
            "SHAP": "Đóng góp SHAP (µg/m³)"})
        editorial_table(details, caption="Các đóng góp chỉ giải thích dự báo của XGBoost tại thời điểm được chọn.")


def classification_insights():
    st.subheader("Phân loại theo ngưỡng PM2.5 — kết quả đã lưu")
    classification = load("classification")
    if classification is not None:
        classification_view = classification.rename(columns={
            "Model": "Mô hình", "Approach": "Phương pháp", "Accuracy": "Accuracy",
            "Macro_F1": "Macro-F1", "Weighted_F1": "Weighted-F1", "AUC_ROC_macro": "AUC-ROC",
        })
        editorial_table(classification_view,
                        caption="Kết quả phân loại trên tập Test; số liệu giữ nguyên từ báo cáo đánh giá.")
        classification_plot = _short_model_axis(classification)
        fig = px.bar(classification_plot, x="Model_Axis", y="Macro_F1", color="Approach",
                     custom_data=["Model", "Accuracy"],
                     labels={"Model_Axis": "Mô hình", "Macro_F1": "Macro-F1",
                             "Approach": "Phương pháp"},
                     category_orders={"Model_Axis": list(classification_plot["Model_Axis"])})
        fig.update_traces(hovertemplate=("%{customdata[0]}<br>Macro-F1: %{y:.4f}"
                                         "<br>Accuracy: %{customdata[1]:.4f}<extra></extra>"))
        fig.update_xaxes(tickangle=-20)
        show(fig, "Macro-F1 theo phương pháp")
    with st.expander("Cách đọc kết quả phân loại", expanded=False):
        st.write("Phân loại trực tiếp dự đoán nhãn; ánh xạ ngưỡng suy ra mức từ dự báo PM2.5. "
                 "Các chỉ số trong bảng phản ánh bộ nhãn nghiên cứu, không phải đánh giá cho AQI NowCast mới.")
    confusion = load("confusion")
    if confusion is not None:
        labels = {"Count_RF_Direct": "Random Forest · phân loại trực tiếp",
                  "Count_XGB_Direct": "XGBoost · phân loại trực tiếp",
                  "Count_XGB_Mapped": "XGBoost · hồi quy → ngưỡng"}
        column = st.selectbox("Confusion matrix · Test", CM_COLUMNS, format_func=labels.get)
        matrix = confusion_table(confusion, column)
        fig = confusion_matrix_chart(matrix)
        show(fig, "Ma trận nhầm lẫn · Tập Test", "Nhãn thật")
        editorial_table(matrix.rename_axis("Nhãn thật").reset_index())
        with st.expander("Phạm vi ma trận nhầm lẫn", expanded=False):
            st.write("Ma trận từ kết quả hiện có chỉ trình bày bốn nhãn được xuất. "
                     "Chưa có bằng chứng đánh giá đầy đủ trên cả sáu cấp độ; các ô thiếu không tự coi bằng 0.")
    st.markdown('<p class="ua-hint">Các chỉ số phân loại trên đây thuộc thang ngưỡng PM2.5 của nghiên cứu.</p>',
                unsafe_allow_html=True)
