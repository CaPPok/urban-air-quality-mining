"""LSTM feature windows and trusted-runtime inference; no file reads on import."""
from threading import RLock
import numpy as np
import pandas as pd

from app.core import FEATURES, MODELING_LOCATION, ValidationError, local_timestamp, replay_features, validate_features

INSUFFICIENT = "Không đủ dữ liệu liên tục để dự báo bằng LSTM tại thời điểm này."


def validate_config(config):
    if not isinstance(config, dict):
        raise ValidationError("Cấu hình LSTM phải là JSON object.")
    required = ("input_dim", "hidden_dim", "num_layers", "dropout", "seq_len", "features")
    if any(key not in config for key in required):
        raise ValidationError("Cấu hình LSTM thiếu kiến trúc, seq_len hoặc features.")
    for key in ("input_dim", "hidden_dim", "num_layers", "seq_len"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValidationError(f"Cấu hình LSTM {key} không hợp lệ.")
    if config["input_dim"] != 7 or config["seq_len"] != 6 or tuple(config["features"]) != FEATURES:
        raise ValidationError("Checkpoint LSTM không khớp hợp đồng 6 giờ × 7 features.")
    dropout = config["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
        raise ValidationError("Dropout LSTM không hợp lệ.")
    return {key: config[key] for key in required}


def sequence_features(segment, origin, seq_len=6):
    if seq_len != 6:
        raise ValidationError("Phase 2 yêu cầu seq_len=6.")
    stamp = local_timestamp(origin)
    grid = pd.date_range(stamp-pd.Timedelta(hours=5), stamp, freq="h")
    rows = segment.loc[segment.datetime.isin(grid)].sort_values("datetime")
    if (len(rows) != 6 or rows.datetime.duplicated().any()
            or not pd.DatetimeIndex(rows.datetime).equals(grid)
            or rows.location.nunique() != 1 or rows.location_segment_id.nunique() != 1
            or rows.location.iloc[0] != MODELING_LOCATION):
        raise ValidationError(INSUFFICIENT)
    try:
        # Check every stored row against its own causal past, never against t+1.
        checked = [replay_features(segment, point) for point in grid]
        return pd.concat(checked).loc[:, list(FEATURES)]
    except (ValidationError, KeyError) as exc:
        raise ValidationError(f"{INSUFFICIENT} {exc}") from exc


def validate_scalers(scaler_x, scaler_y):
    for scaler, size in ((scaler_x, 7), (scaler_y, 1)):
        if getattr(scaler, "n_features_in_", None) != size:
            raise ValidationError("Scaler LSTM thiếu metadata hoặc sai số features.")
    names = getattr(scaler_x, "feature_names_in_", None)
    if names is not None and tuple(names) != FEATURES:
        raise ValidationError("Scaler X sai tên/thứ tự features.")
    if not callable(getattr(scaler_x, "transform", None)) or not callable(getattr(scaler_y, "inverse_transform", None)):
        raise ValidationError("Scaler LSTM không hỗ trợ transform/inverse_transform.")


class LSTMHandle:
    def __init__(self, model, scaler_x, scaler_y, config):
        self.config = validate_config(config)
        validate_scalers(scaler_x, scaler_y)
        self.model, self.scaler_x, self.scaler_y = model, scaler_x, scaler_y
        self.lock = RLock()
        self.model.eval()

    def predict_sequence(self, features):
        import torch
        x = validate_features(features)
        if x.shape != (6, 7):
            raise ValidationError("LSTM cần đầu vào (6,7).")
        try:
            with self.lock, torch.no_grad():
                scaled = np.asarray(self.scaler_x.transform(x), dtype=np.float32)
                if scaled.shape != (6, 7) or not np.isfinite(scaled).all():
                    raise ValidationError("Scaler X trả về dữ liệu không hợp lệ.")
                tensor = torch.as_tensor(scaled.reshape(1, 6, 7), dtype=torch.float32, device="cpu")
                output = self.model(tensor).detach().cpu().numpy()
                if output.shape != (1,) or not np.isfinite(output).all():
                    raise ValidationError("LSTM trả về output không hợp lệ.")
                restored = np.asarray(self.scaler_y.inverse_transform(output.reshape(1, 1)), dtype=float)
                if restored.shape != (1, 1) or not np.isfinite(restored).all() or (restored < 0).any():
                    raise ValidationError("LSTM trả PM2.5 âm/NaN/vô cực hoặc sai kích thước; không clipping.")
                return float(restored[0, 0])
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError("Không thể inference LSTM; kiểm tra checkpoint và phiên bản scaler/PyTorch.") from exc
