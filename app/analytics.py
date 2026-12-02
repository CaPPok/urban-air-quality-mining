"""Pure contracts for temporal heatmap and saved classification results."""
import numpy as np
import pandas as pd
from app.core import PM25, ValidationError, local_timestamp, observed_values


def temporal_heatmap(frame, start_day=None, end_day=None):
    if frame.empty:
        raise ValidationError("Không có dữ liệu heatmap.")
    times = pd.DatetimeIndex([local_timestamp(t) for t in frame.datetime])
    if times.duplicated().any() or frame.location.nunique() != 1 or frame.location_segment_id.nunique() != 1:
        raise ValidationError("Heatmap cần một segment với timestamp duy nhất.")
    values = observed_values(frame[PM25]).to_numpy(float)
    first = times.min().date() if start_day is None else pd.Timestamp(start_day).date()
    last = times.max().date() if end_day is None else pd.Timestamp(end_day).date()
    if first > last:
        raise ValidationError("Khoảng ngày heatmap không hợp lệ.")
    days = pd.date_range(first, last, freq="D")
    table = pd.DataFrame({"day": times.strftime("%Y-%m-%d"), "hour": times.hour, "value": values})
    return table.pivot(index="day", columns="hour", values="value").reindex(
        index=days.strftime("%Y-%m-%d"), columns=range(24))


def validate_classification(frame):
    required = ["Model", "Approach", "Accuracy", "Macro_F1"]
    if frame.empty or frame.columns.duplicated().any() or not set(required).issubset(frame):
        raise ValidationError("Classification CSV thiếu Model/Approach/Accuracy/Macro_F1.")
    out = frame[required].copy()
    if out[["Model", "Approach"]].isna().any().any() or out.duplicated(["Model", "Approach"]).any():
        raise ValidationError("Classification CSV có định danh trùng/thiếu.")
    for column in ("Accuracy", "Macro_F1"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
        if not np.isfinite(out[column]).all() or not out[column].between(0, 1).all():
            raise ValidationError(f"{column} phải nằm trong [0,1].")
    return out


CM_COLUMNS = ("Count_RF_Direct", "Count_XGB_Direct", "Count_XGB_Mapped")


def validate_confusion(frame):
    if frame.empty or frame.columns.duplicated().any() or not {"True_Label", "Pred_Label", *CM_COLUMNS}.issubset(frame):
        raise ValidationError("Confusion CSV không khớp schema long-form từ evaluate.py.")
    if frame[["True_Label", "Pred_Label"]].isna().any().any() or frame.duplicated(["True_Label", "Pred_Label"]).any():
        raise ValidationError("Confusion CSV có cặp nhãn trùng/thiếu.")
    out = frame[["True_Label", "Pred_Label", *CM_COLUMNS]].copy()
    for column in CM_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")
        values = out[column].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValidationError("Confusion counts phải là số nguyên không âm.")
    return out


def confusion_table(frame, column):
    checked = validate_confusion(frame)
    labels = list(dict.fromkeys([*checked.True_Label, *checked.Pred_Label]))
    return checked.pivot(index="True_Label", columns="Pred_Label", values=column).reindex(index=labels, columns=labels)
