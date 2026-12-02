"""TreeSHAP contract tests; independent of Streamlit and project checkpoints."""
import unittest

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from app.core import FEATURES, ValidationError
from app.explain import explain_xgboost


def sample_features(count=48):
    # Numeric, causal-shaped 7-feature samples. No future target is an input.
    hour = np.arange(count) % 24
    month = (np.arange(count) // 4) % 12 + 1
    concentration = 18.0 + np.arange(count) * .42
    return pd.DataFrame({
        FEATURES[0]: concentration,
        FEATURES[1]: concentration + 2.3,
        FEATURES[2]: 26.0 + np.cos(hour / 24 * 2 * np.pi),
        FEATURES[3]: np.sin(hour / 24 * 2 * np.pi),
        FEATURES[4]: np.cos(hour / 24 * 2 * np.pi),
        FEATURES[5]: np.sin((month - 1) / 12 * 2 * np.pi),
        FEATURES[6]: np.cos((month - 1) / 12 * 2 * np.pi),
    })


class TestXGBTreeSHAP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = sample_features()
        y = 4.0 + .75 * cls.x[FEATURES[0]] + .2 * cls.x[FEATURES[1]]
        cls.model = XGBRegressor(n_estimators=12, max_depth=2, learning_rate=.2, n_jobs=1, random_state=13)
        cls.model.fit(cls.x, y)

    def test_reconstructs_same_prediction(self):
        for index in (0, 19, 45):
            result = explain_xgboost(self.model, self.x.iloc[[index]])
            self.assertEqual(tuple(result.contributions.Feature), FEATURES)
            self.assertEqual(len(result.contributions), 7)
            self.assertAlmostEqual(
                result.baseline_pm25 + float(result.contributions.SHAP.sum()),
                result.predicted_pm25, places=3,
            )
            self.assertAlmostEqual(result.predicted_pm25, float(self.model.predict(self.x.iloc[[index]])[0]), places=3)

    def test_requires_one_row(self):
        with self.assertRaisesRegex(ValidationError, "một thời điểm"):
            explain_xgboost(self.model, self.x.iloc[:2])

    def test_rejects_incomplete_input(self):
        with self.assertRaisesRegex(ValidationError, "Thiếu feature"):
            explain_xgboost(self.model, self.x.iloc[[0]].drop(columns=FEATURES[2]))

    def test_does_not_explain_a_different_prediction(self):
        class BrokenPrediction:
            def __init__(self, underlying):
                self.underlying = underlying
            def get_booster(self):
                return self.underlying.get_booster()
            def predict(self, features):
                return np.array([1000.0])
        with self.assertRaisesRegex(ValidationError, "Tổng SHAP không khớp"):
            explain_xgboost(BrokenPrediction(self.model), self.x.iloc[[0]])


if __name__ == "__main__":
    unittest.main()
