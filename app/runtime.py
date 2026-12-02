"""Runtime-only read adapters. No file access occurs merely by importing this module."""
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd
import streamlit as st

from app.core import FEATURES, ValidationError, prepare_observations, validate_metrics

ROOT = Path(__file__).absolute().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "openaq_cmt8_preprocessed.csv"
MODEL_PATH = ROOT / "artifacts" / "models" / "xgb_regressor.json"
METRICS_PATH = ROOT / "artifacts" / "metrics" / "regression_comparison.csv"
LSTM_PATH = ROOT / "artifacts" / "models" / "lstm_regressor.pt"
LSTM_CONFIG_PATH = ROOT / "artifacts" / "models" / "lstm_config.json"
SCALER_X_PATH = ROOT / "artifacts" / "models" / "scaler_x.joblib"
SCALER_Y_PATH = ROOT / "artifacts" / "models" / "scaler_y.joblib"
CLASSIFICATION_PATH = ROOT / "artifacts" / "metrics" / "classification_comparison.csv"
CONFUSION_PATH = ROOT / "artifacts" / "metrics" / "confusion_matrix_test.csv"


def file_version(path: Path) -> tuple[int, int]:
    # Only called by UI at user runtime; never glob directories or write files.
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False, max_entries=4)
def read_observations(path: str, version: tuple[int, int]) -> pd.DataFrame:
    return prepare_observations(pd.read_csv(path))


@st.cache_data(show_spinner=False, max_entries=4)
def read_metrics(path: str, version: tuple[int, int]) -> pd.DataFrame:
    return validate_metrics(pd.read_csv(path))


class ModelHandle:
    def __init__(self, model, named_features: bool):
        self.model = model
        self.named_features = named_features
        self.lock = RLock()

    def predict(self, x):
        with self.lock:
            return self.model.predict(x)

    def explain(self, row):
        """TreeSHAP for exactly one row, under the same lock as inference."""
        from app.explain import explain_xgboost
        with self.lock:
            return explain_xgboost(self.model, row)

    def importance(self):
        with self.lock:
            values = np.asarray(self.model.feature_importances_, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValidationError("Checkpoint không cung cấp feature importance hợp lệ.")
        return pd.DataFrame({"Feature": FEATURES, "Importance": values})


@st.cache_resource(show_spinner=False, max_entries=2)
def read_model(path: str, version: tuple[int, int]) -> ModelHandle:
    import json
    from xgboost import XGBRegressor

    model = XGBRegressor(n_jobs=1)
    model.load_model(path)
    booster = model.get_booster()
    if booster.num_features() != len(FEATURES):
        raise ValidationError("Checkpoint không có đúng 7 features.")
    names = booster.feature_names
    if names is not None and tuple(names) != FEATURES:
        raise ValidationError("Tên hoặc thứ tự features trong checkpoint không khớp pipeline.")
    objective = json.loads(booster.save_config())["learner"]["objective"]["name"]
    if objective != "reg:squarederror":
        raise ValidationError("Checkpoint không có objective reg:squarederror như đường training đã khảo sát.")
    return ModelHandle(model, named_features=names is not None)


@st.cache_resource(show_spinner=False, max_entries=2)
def read_lstm(versions: tuple) -> object:
    """Only fixed project paths, never uploaded joblib/torch files.

    versions includes all four files, so replacing either scaler invalidates
    the resource. Called only after the user selects LSTM at runtime.
    """
    import inspect
    import json
    import joblib
    import torch
    from src.air_quality_mining.models import LSTMRegressor
    from app.lstm import LSTMHandle, validate_config

    with LSTM_CONFIG_PATH.open(encoding="utf-8") as source:
        config = validate_config(json.load(source))
    model = LSTMRegressor(**{key: config[key] for key in ("input_dim", "hidden_dim", "num_layers", "dropout")})
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    # On old torch only the fixed, trusted project checkpoint may be unpickled.
    state = torch.load(str(LSTM_PATH), **kwargs)
    model.load_state_dict(state, strict=True)
    model.to("cpu")
    return LSTMHandle(model, joblib.load(SCALER_X_PATH), joblib.load(SCALER_Y_PATH), config)


@st.cache_data(show_spinner=False, max_entries=4)
def read_classification(path: str, version: tuple[int, int]) -> pd.DataFrame:
    from app.analytics import validate_classification
    return validate_classification(pd.read_csv(path))


@st.cache_data(show_spinner=False, max_entries=4)
def read_confusion(path: str, version: tuple[int, int]) -> pd.DataFrame:
    from app.analytics import validate_confusion
    return validate_confusion(pd.read_csv(path))
