"""Streamlit-independent estimated hourly PM2.5 sub-index, QD 1459 (2019).

Reference: section 2.2.1, Table 2, pages 4–6 of SOURCE. This is neither a
station composite nor a certification of the input measurement quality.
Newest-first slots retain their true hourly ages even when data are missing.
"""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from app.core import PM25, ValidationError, local_timestamp, observed_values

SOURCE = "https://cem.gov.vn/storage/news_file_attach/QD%201459%20TCMT%20ngay%2012.11.2019%20AQI.pdf"
CONCENTRATION = (0, 25, 50, 80, 150, 250, 350, 500)
INDEX = (0, 50, 100, 150, 200, 300, 400, 500)
LABELS = ("Tốt", "Trung bình", "Kém", "Xấu", "Rất xấu", "Nguy hại")


@dataclass(frozen=True)
class AQIEstimate:
    value: int
    nowcast: float
    level: str
    valid_hours: int
    at_upper_limit: bool


def pm25_index(concentration: float) -> int:
    """Linear Table-2 interpolation, nearest integer (half up), upper bin 500.

    At/above 500 µg/m³ Table 2 specifies index 500. The original predicted
    concentration is NEVER clipped or replaced by this bounded index.
    """
    value = float(concentration)
    if not np.isfinite(value) or value < 0:
        raise ValidationError("Nồng độ dùng tính AQI phải hữu hạn, không âm.")
    return int(math.floor(float(np.interp(value, CONCENTRATION, INDEX)) + .5))


def index_level(value: int) -> str:
    if not np.isfinite(value) or value < 0 or value > 500 or value != int(value):
        raise ValidationError("AQI phải là số nguyên từ 0 đến 500.")
    return LABELS[int(np.searchsorted([50, 100, 150, 200, 300], value, side="left"))]


def nowcast_pm25(newest_first) -> float | None:
    """12 hourly slots; at least 2 of first 3 must be valid. NaN means missing.

    Negative/infinite concentrations are rejected, not treated as zero. The
    all-zero case returns 0 (constant-series limit) to avoid undefined 0/0.

    QD 1459/QD-TCMT, section 2.2.1(a) has two DIFFERENT formulas:
      * w > 0.5: weighted mean normalized by the sum of valid weights;
      * w = 0.5: sum(0.5 ** i * c_i), i = 1..12, WITHOUT normalization.
    For missing c_i the term is zero but its hour position is not shifted.
    """
    values = np.asarray(newest_first, dtype=float)
    if values.shape != (12,):
        raise ValidationError("NowCast cần đúng 12 vị trí giờ, kể cả giờ thiếu.")
    if np.isinf(values).any() or (values < 0).any():
        raise ValidationError("NowCast không nhận PM2.5 âm hoặc vô cực.")
    valid = np.isfinite(values)
    if valid[:3].sum() < 2:
        return None
    maximum = values[valid].max()
    if maximum == 0:
        # Every valid hour is zero; w*=0/0 is undefined but NowCast is 0.
        return 0.0
    weight = max(.5, float(values[valid].min() / maximum))
    if weight == .5:
        # QD 1459, section 2.2.1(a): unlike w > .5, NO denominator.
        # Exponents are 1..12; missing hours contribute zero at their own age.
        weights = .5 ** np.arange(1, 13)
        return float(np.sum(weights[valid] * values[valid]))
    weights = weight ** np.arange(12)
    # The normalized formula applies ONLY when w > 0.5.
    # Mask both numerator and denominator, preserving the real hour gaps.
    return float(np.sum(weights[valid] * values[valid]) / weights[valid].sum())


def forecast_aqi(segment: pd.DataFrame, origin, prediction: float) -> AQIEstimate | None:
    """Prediction is c1 at t+1; c2..c12 are raw observations at t..t-10h."""
    stamp = local_timestamp(origin)
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        raise ValidationError("Dự báo PM2.5 không hợp lệ để tính AQI.")
    current = segment.loc[segment.datetime == stamp]
    if len(current) != 1:
        raise ValidationError("Không xác định duy nhất segment tại t để tính AQI.")
    row = current.iloc[0]
    past = segment.loc[(segment.datetime <= stamp)
                       & (segment.location == row.location)
                       & (segment.location_segment_id == row.location_segment_id)]
    if past.datetime.duplicated().any():
        raise ValidationError("Timestamp trùng trong lịch sử AQI.")
    grid = pd.date_range(stamp - pd.Timedelta(hours=10), stamp, freq="h")
    raw = observed_values(past.set_index("datetime")[PM25]).reindex(grid)
    slots = np.r_[prediction, raw.to_numpy(float)[::-1]]
    concentration = nowcast_pm25(slots)
    if concentration is None:
        return None
    value = pm25_index(concentration)
    return AQIEstimate(value, concentration, index_level(value),
                       int(np.isfinite(slots).sum()), concentration >= 500)


# General exposure guidance, not personal medical advice. Separate audiences.
GUIDANCE = {
    "Tốt": ("Có thể duy trì hoạt động thường ngày; tiếp tục theo dõi thông tin địa phương.",
             "Theo dõi phản ứng cá nhân và hướng dẫn sức khỏe đã được tư vấn."),
    "Trung bình": ("Theo dõi chất lượng không khí khi lên kế hoạch hoạt động dài ngoài trời.",
                    "Cân nhắc giảm thời gian hoặc cường độ vận động ngoài trời nếu thấy khó chịu."),
    "Kém": ("Cân nhắc giảm hoạt động gắng sức kéo dài ngoài trời.",
            "Ưu tiên hoạt động nhẹ hơn, ở thời điểm hoặc nơi ít ô nhiễm hơn."),
    "Xấu": ("Giảm thời lượng và cường độ hoạt động ngoài trời; theo dõi cảnh báo địa phương.",
            "Hạn chế hoạt động gắng sức ngoài trời, ưu tiên nơi có không khí sạch hơn."),
    "Rất xấu": ("Hạn chế hoạt động ngoài trời, nhất là vận động gắng sức.",
                "Tránh hoạt động gắng sức ngoài trời và làm theo hướng dẫn của nhân viên y tế."),
    "Nguy hại": ("Cân nhắc hoãn hoạt động ngoài trời, ưu tiên nơi có không khí sạch hơn.",
                 "Giảm tối đa phơi nhiễm và theo dõi hướng dẫn của cơ quan y tế địa phương."),
}
