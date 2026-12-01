"""Four runtime pages. Data and checkpoints load only when needed."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.core import (FEATURES, HEALTH_SOURCE, LEVELS, MODELING_LOCATION, PM25,
                      ValidationError, actual_next_hour, eligible_origins,
                      local_timestamp, observed_values, parse_feature_csv,
                      predict_checked, replay_features, segment_coordinates,
                      warning_level)
from app.presentation import (GREEN, editorial_table, hero, series_chart, show,
                              overview_hero, fact_strip, aside_note)
from app.runtime import (DATA_PATH, METRICS_PATH, MODEL_PATH, file_version,
                         read_metrics, read_model, read_observations)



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
    path, reader = {"data":(DATA_PATH,read_observations),
                    "model":(MODEL_PATH,read_model),
                    "metrics":(METRICS_PATH,read_metrics)}[kind]
    try:
        return reader(str(path),file_version(path))
    except FileNotFoundError:
        st.warning(f"Chưa có file: {path.relative_to(path.parents[2]) if kind != 'data' else 'data/processed/openaq_cmt8_preprocessed.csv'}. Cung cấp file hiện có rồi tải lại trang.")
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
    st.caption(f"{len(segment):,} bản ghi · {segment.datetime.min():%d/%m/%Y %H:%M} — {segment.datetime.max():%d/%m/%Y %H:%M} · UTC+7")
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
    valid=frame.assign(pm=observed_values(frame[PM25])).dropna(subset=["pm"])
    if not valid.empty:
        show(px.histogram(valid,x="pm",nbins=40,labels={"pm":"PM2.5 · µg/m³"}),"Phân bố quan trắc","Số quan trắc")
        hourly=valid.assign(hour=valid.datetime.dt.hour).groupby("hour").pm.agg(["mean","count"]).reset_index()
        show(px.bar(hourly,x="hour",y="mean",hover_data=["count"],labels={"hour":"Giờ Việt Nam","mean":"PM2.5 trung bình"}),"Chu kỳ trong ngày","µg/m³")
        if "temperature_c" in valid:
            paired=valid.assign(temperature_c=observed_values(valid.temperature_c,False)).dropna(subset=["temperature_c"])
            show(px.scatter(paired,x="temperature_c",y="pm",opacity=.35,labels={"temperature_c":"Nhiệt độ · °C","pm":"PM2.5 · µg/m³"}),"Nhiệt độ và PM2.5 — tương quan không chứng minh nhân quả")
    st.subheader("Bảy features, một hợp đồng đầu vào")
    st.code("\n".join(f"{i+1}. {name}" for i,name in enumerate(FEATURES)),language=None)
    st.write("PM2.5 và nhiệt độ causal: chỉ điền tiến tối đa 2 giờ trong cùng segment. Rolling: trung bình PM2.5 raw từ t−23h đến t, tối thiểu 18 số đo hợp lệ. XGBoost nhận trực tiếp 7 features, không qua scaler.")
    st.code("hour_sin/cos = sin/cos(2π × hour / 24)\nmonth_sin/cos = sin/cos(2π × (month − 1) / 12)",language=None)


def research_notice():
    st.caption("Phân mức PM2.5 theo ngưỡng nghiên cứu, không phải VN-AQI chính thức và không phải cảnh báo thời gian thực.")
    with st.expander("Ngưỡng và hướng dẫn tham khảo", expanded=True):
        editorial_table(pd.DataFrame({"PM2.5 · µg/m³":["[0, 25)","[25, 50)","[50, 80)","[80, 150)","[150, 250)","≥ 250"],"Mức":[v.label for v in LEVELS]}))
        st.write(f"Gợi ý giảm phơi nhiễm chỉ để tham khảo; các ngưỡng trên không do WHO ban hành. [Thông tin chung của WHO]({HEALTH_SOURCE}).")


def historical(model):
    st.caption("Hồi cứu một thời điểm quá khứ bằng checkpoint hiện có; kết quả chưa chắc là đánh giá độc lập ngoài mẫu.")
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
            st.error(str(exc))
            return
        st.caption(f"Dự báo cho {origin + pd.Timedelta(hours=1):%d/%m/%Y %H:%M} (UTC+7).")
        forecast = None
        if st.button("Chạy dự báo PM2.5 t+1", disabled=model is None,
                     type="primary", width="stretch"):
            try:
                value = float(predict_checked(model, x)[0])
                actual = actual_next_hour(segment, origin)  # after inference only
                level = warning_level(value)
                forecast = (value, actual, level)
            except ValidationError as exc:
                st.error(str(exc))

        if forecast is not None:
            value, actual, level = forecast
            st.markdown(
                '<div class="ua-forecast-result">'
                '<div class="ua-result-kicker">PM2.5 DỰ BÁO · t+1</div>'
                f'<div class="ua-result-number">{value:.2f} <small>µg/m³</small></div>'
                f'<div class="ua-result-level">Mức cảnh báo nghiên cứu: {level.label}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            if actual is None:
                st.caption("Không có số đo thật hợp lệ tại t+1 để đối chiếu.")
            else:
                m1, m2 = st.columns(2, gap="small")
                m1.metric("Quan trắc thật t+1", f"{actual:.2f}")
                m2.metric("Sai số tuyệt đối", f"{abs(actual - value):.2f}")
            st.markdown("**Khuyến nghị tham khảo**")
            st.write(level.guidance)

    with left_col:
        st.markdown('<div class="ua-mini-eyebrow">Dữ liệu lịch sử & dự báo</div>', unsafe_allow_html=True)
        past = segment.loc[
            (segment.datetime <= origin)
            & (segment.datetime >= origin - pd.Timedelta(hours=23))
        ]
        fig = series_chart(past, {PM25: "Quan trắc PM2.5 đến t"})
        if forecast is not None:
            value, actual, level = forecast
            target = (origin + pd.Timedelta(hours=1)).tz_localize(None)
            fig.add_trace(go.Scatter(
                x=[target], y=[value], mode="markers", name="Dự báo t+1",
                marker=dict(size=13, symbol="diamond", color=level.color),
            ))
            if actual is not None:
                fig.add_trace(go.Scatter(
                    x=[target], y=[actual], mode="markers", name="Quan trắc thật t+1",
                    marker=dict(size=12, symbol="circle-open"),
                ))
        show(fig, "Diễn biến PM2.5 gần thời điểm dự báo", "µg/m³")
        st.caption("Nguồn: các số đo thực tế trước và tại t. Dấu dự báo chỉ hiển thị sau khi bấm chạy.")
        aside_note("Cách đọc kết quả", [
            "Mô hình dự báo nồng độ bụi mịn tại giờ kế tiếp. Đây là dự báo hồi cứu, không phải dữ liệu thời gian thực.",
            "Nếu có số đo thật tại t+1, ứng dụng hiển thị riêng để so sánh. Các mức cảnh báo chỉ là phân loại theo ngưỡng nghiên cứu.",
        ])

    # Full-width row BELOW both the chart and the prediction settings.
    # A compact vertical feature/value table avoids horizontal scrolling.
    st.markdown('<div class="ua-section-rule"></div>', unsafe_allow_html=True)
    with st.container(key="ua_features_fullwidth"):
        with st.expander("Xem 7 features đã kiểm tra", expanded=True):
            feature_rows = pd.DataFrame({
                "Đặc trưng": list(FEATURES),
                "Giá trị": [f"{float(x.iloc[0][name]):.6f}" for name in FEATURES],
            })
            editorial_table(
                feature_rows,
                caption=f"Đầu vào XGBoost tại {origin:%d/%m/%Y %H:%M} (UTC+7) · 7 đặc trưng, không có target t+1.",
            )


def batch(model):
    st.write("Tải CSV UTF-8 gồm đúng tên 7 features. Các cột phụ không được đưa vào model. Giới hạn 10 MB / 50.000 hàng.")
    st.code(",".join(FEATURES),language=None)
    st.caption("Có thể thêm datetime có múi giờ để kiểm tra encoding giờ/tháng. Không có datetime thì ứng dụng chỉ kiểm tra cặp sin/cos hợp lệ, không xác nhận được tháng thực tế. Nhiệt độ âm được phép; PM2.5 âm bị từ chối.")
    upload=st.file_uploader("CSV features",type=["csv"])
    if upload is None:return
    try:
        original,x=parse_feature_csv(upload.getvalue())
    except ValidationError as exc:
        st.error(str(exc));return
    st.write(f"{len(x):,} hàng hợp lệ về schema.")
    st.dataframe(x.head(20),hide_index=True,width="stretch")
    consent=st.checkbox("Tôi xác nhận features dùng cùng đơn vị, vị trí huấn luyện và công thức causal/rolling; mỗi hàng chỉ dùng thông tin đến t.")
    st.caption("CSV features không đủ bằng chứng để ứng dụng xác minh lịch sử rolling, segment hoặc nguồn dữ liệu. Kết quả là dự báo có điều kiện theo đầu vào cung cấp.")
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
        st.caption("Xem trước tối đa 100 hàng; file tải xuống chứa toàn bộ kết quả. Không tính metrics khi CSV không có số đo raw được xác minh.")
        st.download_button("Tải kết quả CSV",result.to_csv(index=False).encode("utf-8-sig"),"pm25_predictions.csv","text/csv")
    except ValidationError as exc:st.error(str(exc))


def prediction():
    introduction, setup = st.columns([1.5, 1], gap="large")
    with introduction:
        hero("03 / PREDICTION & WARNING", "Dự báo PM2.5", "và cảnh báo.",
             "Dự báo nồng độ bụi mịn giờ kế tiếp bằng XGBoost; phân mức và diễn giải với đúng giới hạn dữ liệu.")
    with setup:
        st.markdown('<div class="ua-mini-eyebrow">Chế độ dự báo</div>', unsafe_allow_html=True)
        mode = editorial_choice(
            "Chế độ dự báo",
            (("Historical replay", "replay"), ("CSV batch", "csv")),
            "ua_prediction_mode",
        )
        st.caption("Hồi cứu theo lịch sử hoặc tải file đặc trưng để dự báo theo lô.")

    model = load("model")
    if model is not None and not model.named_features:
        st.warning("Checkpoint không lưu tên features. Chỉ xác minh được 7 cột từ schema source; cần đối chiếu provenance.")

    (historical if mode == "Historical replay" else batch)(model)
    st.markdown('<div class="ua-section-rule"></div>', unsafe_allow_html=True)
    research_notice()  # open by default; user may collapse it


def insights():
    hero("04 / MODEL INSIGHTS", "Hiệu năng mô hình,", "có bằng chứng.",
         "Đọc kết quả đã lưu tại runtime, không thực thi lại evaluation hoặc thay đổi checkpoint.")
    metrics = load("metrics")
    if metrics is not None:
        c1, c2 = st.columns([.8, 1.2], gap="large")
        with c1:
            split = editorial_choice(
                "Tập đánh giá", (("Val", "val"), ("Test", "test")),
                "ua_insights_split",
            )
        with c2:
            metric = st.selectbox("Chỉ số", ["RMSE", "MAE", "R2"])
        chart_col, interpretation_col = st.columns([1.75, .85], gap="large")
        with chart_col:
            show(px.bar(metrics, x="Model", y=f"{split}_{metric}"),
                 f"So sánh mô hình · {split} · {metric}",
                 "µg/m³" if metric != "R2" else "R²")
        with interpretation_col:
            aside_note("Đọc chỉ số đánh giá", [
                "RMSE và MAE càng nhỏ càng tốt. R² càng cao càng tốt và có thể âm.",
                "LSTM có thể sử dụng số lượng mẫu khác các mô hình dạng bảng; không kết luận thứ hạng chỉ từ một biểu đồ.",
            ])
        editorial_table(metrics, caption="Nguồn: regression_comparison.csv · không tự chạy lại đánh giá.")
    st.caption("Các mô hình có thể sử dụng tập mẫu đánh giá khác nhau. Cần đối chiếu cùng timestamp trước khi khẳng định thứ hạng.")
    st.subheader("XGBoost sử dụng features như thế nào?")
    model = load("model")
    if model is not None:
        if not model.named_features:
            st.warning("Checkpoint không có tên features để xác minh thứ tự; không vẽ importance theo tên.")
        else:
            try:
                importance = model.importance().sort_values("Importance")
                show(px.bar(importance, x="Importance", y="Feature", orientation="h"),
                     "Feature importance từ checkpoint")
                st.caption("Feature importance không chứng minh quan hệ nhân quả; loại importance phụ thuộc phiên bản và cấu hình XGBoost.")
            except Exception as exc:
                st.error(f"Không đọc được feature importance: {exc}")
    st.info("LSTM chỉ có trong bảng so sánh Phase 1; không dùng LSTM inference. Đánh giá phân loại, early stopping và kiểm định thống kê thuộc quy trình khác.")
