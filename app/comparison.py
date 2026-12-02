"""Independent prediction branches, a shared target and raw AQI history."""
from dataclasses import dataclass, field
import pandas as pd

from app.aqi import forecast_aqi
from app.core import actual_next_hour, local_timestamp, predict_checked, replay_features
from app.lstm import sequence_features

MODEL_MODES = ("XGBoost", "LSTM", "So sánh hai mô hình")


def selected_models(mode):
    if mode not in MODEL_MODES:
        raise ValueError("Chế độ model không hợp lệ.")
    return ("XGBoost", "LSTM") if mode == MODEL_MODES[2] else (mode,)


@dataclass
class ForecastRun:
    origin: pd.Timestamp
    target: pd.Timestamp
    predictions: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)
    aqi: dict = field(default_factory=dict)
    aqi_errors: dict = field(default_factory=dict)
    actual: float | None = None


def run_forecasts(segment, origin, handles):
    origin = local_timestamp(origin)
    result = ForecastRun(origin, origin + pd.Timedelta(hours=1))
    for name, handle in handles.items():
        if handle is None:
            result.errors[name] = f"{name}: checkpoint/dependency chưa sẵn sàng."
            continue
        try:
            if name == "XGBoost":
                value = float(predict_checked(handle, replay_features(segment, origin))[0])
            elif name == "LSTM":
                value = handle.predict_sequence(sequence_features(segment, origin, handle.config["seq_len"]))
            else:
                raise ValueError("Model không được hỗ trợ.")
            result.predictions[name] = value
        except Exception as exc:
            result.errors[name] = str(exc)
    # Actual is only accessed after independent inference branches finish.
    if result.predictions:
        result.actual = actual_next_hour(segment, origin)
    for name, value in result.predictions.items():
        try:
            result.aqi[name] = forecast_aqi(segment, origin, value)
        except Exception as exc:
            result.aqi_errors[name] = str(exc)
    return result
