"""Single-prediction TreeSHAP for the trusted XGBoost PM2.5 regressor.

No I/O, no Streamlit, and no training.  XGBoost's ``pred_contribs``
returns seven feature contributions plus one expected-value (bias) term.
For squared-error regression their sum is the predicted concentration.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core import FEATURES, ValidationError, validate_features


@dataclass(frozen=True)
class PredictionExplanation:
    predicted_pm25: float
    baseline_pm25: float
    contributions: pd.DataFrame  # Feature, Value, SHAP (µg/m³)


def explain_xgboost(model, row: pd.DataFrame) -> PredictionExplanation:
    """Explain ONE already-engineered row, in the original seven-feature order.

    ``model`` is the same XGBRegressor instance used for normal inference.
    No re-fitting, background sampling, target access or feature imputation.
    """
    x = validate_features(row)
    if len(x) != 1:
        raise ValidationError("Giải thích SHAP cần đúng một thời điểm dự báo.")

    booster = model.get_booster()
    if booster.num_features() != len(FEATURES):
        raise ValidationError("Checkpoint không khớp 7 đặc trưng để tính SHAP.")
    if booster.feature_names is None or tuple(booster.feature_names) != FEATURES:
        raise ValidationError("Checkpoint thiếu hoặc sai tên đặc trưng; không thể gán SHAP an toàn.")

    try:
        from xgboost import DMatrix

        matrix = DMatrix(x, feature_names=list(FEATURES))
        # sklearn's predict() automatically honors best_iteration, when it
        # exists. Reproduce that same tree range for SHAP, too.
        try:
            best_iteration = model.best_iteration
        except (AttributeError, ValueError):
            best_iteration = None
        opts = ({"iteration_range": (0, int(best_iteration) + 1)}
                if best_iteration is not None else {})
        all_contributions = np.asarray(
            booster.predict(matrix, pred_contribs=True, **opts), dtype=float
        )
        actual_prediction = np.asarray(model.predict(x), dtype=float)
    except Exception as exc:
        raise ValidationError("Không tính được SHAP từ checkpoint XGBoost đang dùng.") from exc

    if all_contributions.shape != (1, len(FEATURES) + 1):
        raise ValidationError("XGBoost trả về số lượng đóng góp SHAP không hợp lệ.")
    if actual_prediction.shape != (1,):
        raise ValidationError("XGBoost trả về dự báo không đúng kích thước.")
    if not np.isfinite(all_contributions).all() or not np.isfinite(actual_prediction).all():
        raise ValidationError("Dự báo hoặc đóng góp SHAP chứa giá trị không hữu hạn.")

    predicted = float(actual_prediction[0])
    reconstructed = float(all_contributions[0].sum())
    if not np.isclose(reconstructed, predicted, rtol=1e-5, atol=1e-3):
        raise ValidationError("Tổng SHAP không khớp dự báo; không hiển thị giải thích sai.")
    if predicted < 0:
        raise ValidationError("Dự báo PM2.5 âm không hợp lệ.")

    contributions = pd.DataFrame({
        "Feature": list(FEATURES),
        "Value": x.iloc[0].to_numpy(dtype=float),
        "SHAP": all_contributions[0, :-1],
    })
    return PredictionExplanation(
        predicted_pm25=predicted,
        baseline_pm25=float(all_contributions[0, -1]),
        contributions=contributions,
    )
