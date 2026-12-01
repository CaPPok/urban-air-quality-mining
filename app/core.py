"""Pure validation and replay logic; no filesystem, Streamlit, training or model loads."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.preprocessing.schema import MODELING_LOCATION, SELECTED_FEATURE_COLUMNS

FEATURES = tuple(SELECTED_FEATURE_COLUMNS)
TIMEZONE = "Asia/Ho_Chi_Minh"
PM25 = "pm2_5_ug_m3"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_ROWS = 50_000


class ValidationError(ValueError):
    """An actionable input or contract error safe to display in the UI."""


@dataclass(frozen=True)
class WarningLevel:
    label: str
    color: str
    guidance: str


# Research bins specified for Phase 1, deliberately independent of legacy scalar AQI.
LEVELS = (
    WarningLevel("Tốt", "#216746", "Theo dõi thêm thông tin chất lượng không khí chính thức khi lên kế hoạch hoạt động."),
    WarningLevel("Trung bình", "#8a6900", "Nhóm nhạy cảm có thể cân nhắc thời gian và địa điểm hoạt động ngoài trời."),
    WarningLevel("Kém", "#ac5a18", "Cân nhắc giảm thời lượng hoặc cường độ vận động ngoài trời nếu chất lượng không khí thực tế xấu."),
    WarningLevel("Xấu", "#ac3837", "Kiểm tra cảnh báo chính thức và cân nhắc dời hoạt động gắng sức sang thời điểm hoặc nơi ít ô nhiễm hơn."),
    WarningLevel("Rất xấu", "#755078", "Ưu tiên giảm tiếp xúc với không khí ô nhiễm; nhóm nhạy cảm nên tham khảo hướng dẫn của nhân viên y tế."),
    WarningLevel("Nguy hại", "#713743", "Theo dõi hướng dẫn của cơ quan địa phương; cân nhắc hoãn hoạt động ngoài trời và chọn nơi có không khí sạch hơn."),
)
HEALTH_SOURCE = "https://www.who.int/news-room/questions-and-answers/item/air-pollution-personal-interventions-and-risk-communication"


def warning_level(value: float) -> WarningLevel:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("PM2.5 phải là số hữu hạn, không âm.") from exc
    if not np.isfinite(number) or number < 0:
        raise ValidationError("PM2.5 phải là số hữu hạn, không âm; không tự thay bằng 0.")
    return LEVELS[int(np.searchsorted([25, 50, 80, 150, 250], number, side="right"))]


def local_timestamp(value) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValidationError("Timestamp không hợp lệ.") from exc
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValidationError("Timestamp phải có múi giờ, ví dụ 2026-01-01T08:00:00+07:00.")
    stamp = stamp.tz_convert(TIMEZONE)
    if stamp != stamp.floor("h"):
        raise ValidationError("Timestamp phải nằm đúng đầu giờ (phút và giây bằng 0).")
    return stamp


def time_features(value) -> dict[str, float]:
    stamp = local_timestamp(value)
    return {
        "hour_sin": float(np.sin(2 * np.pi * stamp.hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * stamp.hour / 24)),
        "month_sin": float(np.sin(2 * np.pi * (stamp.month - 1) / 12)),
        "month_cos": float(np.cos(2 * np.pi * (stamp.month - 1) / 12)),
    }


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Whitelist and order model input. Target/metadata can never enter X."""
    if frame.empty:
        raise ValidationError("CSV không có hàng dữ liệu.")
    if frame.columns.duplicated().any():
        raise ValidationError("CSV có tên cột trùng nhau.")
    missing = [name for name in FEATURES if name not in frame]
    if missing:
        raise ValidationError("Thiếu feature: " + ", ".join(missing))
    x = frame.loc[:, list(FEATURES)].copy()
    for name in FEATURES:
        if x[name].map(lambda v: isinstance(v, (bool, np.bool_))).any():
            raise ValidationError(f"{name}: không chấp nhận giá trị boolean.")
        x[name] = pd.to_numeric(x[name], errors="coerce")
    values = x.to_numpy(dtype=float)
    invalid = ~np.isfinite(values)
    if invalid.any():
        row, col = np.argwhere(invalid)[0]
        raise ValidationError(f"Hàng dữ liệu {row + 1}, cột {FEATURES[col]}: thiếu, không phải số hoặc vô cực.")
    for name in FEATURES[:2]:
        if (x[name] < 0).any():
            raise ValidationError(f"{name}: nồng độ PM2.5 không được âm.")
    for prefix, period in (("hour", 24), ("month", 12)):
        pairs = x[[prefix + "_sin", prefix + "_cos"]].to_numpy(float)
        phases = 2 * np.pi * np.arange(period) / period
        valid_pairs = np.column_stack((np.sin(phases), np.cos(phases)))
        distances = np.max(np.abs(pairs[:, None, :] - valid_pairs[None, :, :]), axis=2)
        if (distances.min(axis=1) > 1e-5).any():
            raise ValidationError(f"Cặp {prefix}_sin/cos không khớp mã hóa chu kỳ {period} bước.")
    if "datetime" in frame:
        expected = pd.DataFrame([time_features(v) for v in frame["datetime"]], index=frame.index)
        if not np.allclose(x[expected.columns].to_numpy(float), expected.to_numpy(float), atol=1e-5, rtol=0):
            raise ValidationError("Features giờ/tháng không khớp datetime địa phương; tháng phải dùng (month - 1).")
    return x.astype(float)


def parse_feature_csv(payload: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValidationError("CSV vượt giới hạn 10 MB.")
    try:
        content = payload.decode("utf-8-sig")
        header = next(csv.reader(io.StringIO(content)))
        if len(header) != len(set(header)):
            raise ValidationError("CSV có tên cột trùng nhau.")
        for row_number, row in enumerate(csv.reader(io.StringIO(content))):
            if row and len(row) != len(header):
                raise ValidationError(f"Dòng CSV {row_number + 1} có số trường khác header.")
        frame = pd.read_csv(io.StringIO(content), nrows=MAX_UPLOAD_ROWS + 1)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, StopIteration, csv.Error) as exc:
        raise ValidationError("Không đọc được CSV UTF-8 phân tách bằng dấu phẩy.") from exc
    if len(frame) > MAX_UPLOAD_ROWS:
        raise ValidationError("CSV vượt giới hạn 50.000 hàng.")
    x = validate_features(frame)
    return frame, x


def prepare_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a preprocessed snapshot for display; never create training data."""
    required = ["datetime", "location", "location_segment_id", PM25]
    missing = [name for name in required if name not in frame]
    if missing:
        raise ValidationError("Dữ liệu lịch sử thiếu cột: " + ", ".join(missing))
    if frame.empty or frame.columns.duplicated().any():
        raise ValidationError("Dữ liệu lịch sử rỗng hoặc có tên cột trùng.")
    out = frame.copy()
    out["datetime"] = pd.DatetimeIndex([local_timestamp(v) for v in out["datetime"]])
    if out[["location", "location_segment_id"]].isna().any().any():
        raise ValidationError("Thiếu định danh vị trí/segment.")
    out["location"] = out["location"].astype(str)
    out["location_segment_id"] = out["location_segment_id"].astype(str)
    if out.duplicated(["location", "datetime"]).any():
        raise ValidationError("Có timestamp trùng trong cùng vị trí; không thể truy xuất duy nhất.")
    for name in [PM25, "temperature_c", "relative_humidity_pct", "latitude", "longitude", *FEATURES,
                 "pm2_5_rolling24h_observed_count"]:
        if name in out:
            out[name] = pd.to_numeric(out[name], errors="coerce")
    # Original values are preserved. Charts use observed_values to exclude invalid measurements.
    return out.sort_values("datetime").reset_index(drop=True)


def observed_values(series: pd.Series, nonnegative: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    valid = np.isfinite(values)
    if nonnegative:
        valid &= values >= 0
    return values.where(valid)


def segment_coordinates(segment: pd.DataFrame) -> tuple[float, float] | None:
    if not {"latitude", "longitude"}.issubset(segment):
        return None
    coords = segment[["latitude", "longitude"]].dropna().drop_duplicates()
    if len(coords) != 1:
        return None
    lat, lon = coords.iloc[0].astype(float)
    if not np.isfinite([lat, lon]).all() or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return float(lat), float(lon)


def eligible_origins(segment: pd.DataFrame) -> pd.DataFrame:
    """Candidate origins from stored features only, never from target availability."""
    if segment.empty or not set(FEATURES).issubset(segment):
        return segment.iloc[:0]
    values = segment[list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    mask = np.isfinite(values.to_numpy(float)).all(axis=1)
    mask &= (values.iloc[:, :2] >= 0).all(axis=1).to_numpy()
    return segment.loc[mask]


def replay_features(segment: pd.DataFrame, origin) -> pd.DataFrame:
    """Verify ONE stored feature row using only measurements at/before origin.

    This is a local contract check, not the EDA/preprocessing pipeline. No target
    is read, required or reconstructed. Missing timestamps retain their gaps.
    """
    stamp = local_timestamp(origin)
    past = segment.loc[segment["datetime"] <= stamp].copy()
    if past.empty or set(past["location"].unique()) != {MODELING_LOCATION}:
        raise ValidationError(f"Phase 1 chỉ dự báo cho vị trí {MODELING_LOCATION}.")
    if past["location_segment_id"].nunique() != 1:
        raise ValidationError("Cửa sổ lịch sử phải thuộc đúng một segment.")
    selected = past.loc[past["datetime"] == stamp]
    if len(selected) != 1:
        raise ValidationError("Không tìm thấy duy nhất quan trắc tại thời điểm t.")
    if "temperature_c" not in past:
        raise ValidationError("Thiếu temperature_c gốc để kiểm tra causal input.")
    x = validate_features(selected)
    if past["datetime"].duplicated().any():
        raise ValidationError("Timestamp bị trùng trong lịch sử.")
    indexed = past.set_index("datetime")
    expected = time_features(stamp)
    for raw_name, feature_name in ((PM25, FEATURES[0]), ("temperature_c", FEATURES[2])):
        grid = pd.date_range(stamp - pd.Timedelta(hours=2), stamp, freq="h")
        raw = observed_values(indexed[raw_name].reindex(grid), nonnegative=(raw_name == PM25))
        usable = raw.dropna()
        if usable.empty:
            raise ValidationError(f"{raw_name}: không có quan trắc hợp lệ trong 2 giờ trước t đến t.")
        expected[feature_name] = float(usable.iloc[-1])
    raw_window = observed_values(indexed[PM25].reindex(pd.date_range(stamp - pd.Timedelta(hours=23), stamp, freq="h")))
    if raw_window.count() < 18:
        raise ValidationError("Rolling 24 giờ chưa đủ 18 quan trắc PM2.5 thật; không dự báo.")
    expected[FEATURES[1]] = float(raw_window.mean())
    if not np.allclose(x.iloc[0].to_numpy(float), [expected[c] for c in FEATURES], atol=1e-5, rtol=1e-6):
        raise ValidationError("Features đã lưu không khớp lịch sử nhân quả/encoding. Cần đối chiếu dữ liệu; ứng dụng không tự sửa features.")
    return x


def actual_next_hour(segment: pd.DataFrame, origin) -> float | None:
    stamp = local_timestamp(origin)
    current = segment.loc[segment["datetime"] == stamp]
    if len(current) != 1:
        return None
    next_row = segment.loc[
        (segment["datetime"] == stamp + pd.Timedelta(hours=1))
        & (segment["location"] == current.iloc[0]["location"])
        & (segment["location_segment_id"] == current.iloc[0]["location_segment_id"])
    ]
    if len(next_row) != 1:
        return None
    value = observed_values(next_row[PM25]).iloc[0]
    return None if pd.isna(value) else float(value)


def predict_checked(model, frame: pd.DataFrame) -> np.ndarray:
    x = validate_features(frame)
    try:
        prediction = np.asarray(model.predict(x), dtype=float)
    except Exception as exc:
        raise ValidationError("Checkpoint không suy luận được với schema 7 features. Hãy kiểm tra phiên bản model và XGBoost.") from exc
    if prediction.shape != (len(x),):
        raise ValidationError("Model trả về kích thước dự báo không hợp lệ.")
    if not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValidationError("Model trả PM2.5 âm/NaN/vô cực. Kết quả bị từ chối, không clipping.")
    return prediction


def validate_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [f"{split}_{metric}" for split in ("Val", "Test") for metric in ("RMSE", "MAE", "R2")]
    missing = [c for c in ["Model", *columns] if c not in frame]
    if missing or frame.empty:
        raise ValidationError("Bảng metrics thiếu dữ liệu hoặc cột: " + ", ".join(missing))
    out = frame[["Model", *columns]].copy()
    if out["Model"].isna().any() or out["Model"].duplicated().any():
        raise ValidationError("Bảng metrics có tên model thiếu hoặc trùng.")
    out[columns] = out[columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(out[columns].to_numpy(float)).all():
        raise ValidationError("Metrics có giá trị thiếu/không hữu hạn.")
    for name in columns:
        if name.endswith(("RMSE", "MAE")) and (out[name] < 0).any():
            raise ValidationError("RMSE/MAE không thể âm.")
        if name.endswith("R2") and (out[name] > 1 + 1e-9).any():
            raise ValidationError("R² không thể lớn hơn 1.")
    return out
