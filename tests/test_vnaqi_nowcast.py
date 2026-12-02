"""QD 1459/2019 hourly PM2.5 sub-index regression tests.

Use: python -m unittest discover -s tests -p 'test_vnaqi_nowcast.py' -v
No checkpoint, CSV data or Streamlit is required.
"""
import unittest

import numpy as np
import pandas as pd

from app.aqi import forecast_aqi, index_level, nowcast_pm25, pm25_index
from app.core import ValidationError


class VNNowcastTests(unittest.TestCase):
    def test_w_half_is_unnormalized_geometric_sum(self):
        # Cmin=0, Cmax=100 -> w=.5. All 12 entries are present.
        slots = [100.0, 0.0] + [0.0] * 10
        self.assertEqual(nowcast_pm25(slots), 50.0)

    def test_w_half_preserves_missing_hour_position_without_renormalization(self):
        # c1=100, c2 missing, c3=0. First 3 still have 2 values.
        slots = [100.0, np.nan, 0.0] + [np.nan] * 9
        self.assertEqual(nowcast_pm25(slots), 50.0)

    def test_w_half_boundary_exactly(self):
        # 10/20 = .5; the unnormalized branch must apply at equality.
        slots = [20.0, 10.0] + [20.0] * 10
        expected = sum((.5 ** (i + 1)) * v for i, v in enumerate(slots))
        self.assertAlmostEqual(nowcast_pm25(slots), expected)

    def test_w_above_half_uses_normalized_weighted_average(self):
        slots = [20.0, 16.0] + [20.0] * 10  # w = 0.8
        weights = .8 ** np.arange(12)
        expected = np.dot(weights, slots) / weights.sum()
        self.assertAlmostEqual(nowcast_pm25(slots), expected)

    def test_official_example_nowcast(self):
        # QD 1459 section 2.3(a), hours 09:00..20:00 (oldest to newest).
        hourly = [26.9, 24.7, 20.5, 23.5, 19.5, 16.5,
                  19.0, 16.5, 20.3, 22.4, 19.6, 20.6]
        calculated = nowcast_pm25(hourly[::-1])
        self.assertAlmostEqual(calculated, 20.3, delta=.1)
        self.assertEqual(pm25_index(20.3), 41)

    def test_all_zero_returns_zero(self):
        self.assertEqual(nowcast_pm25([0.0] * 12), 0.0)

    def test_constant_positive_returns_same_value(self):
        self.assertAlmostEqual(nowcast_pm25([18.0] * 12), 18.0)

    def test_missing_latest_two_disallows_nowcast(self):
        self.assertIsNone(nowcast_pm25([np.nan, np.nan, 10.] + [10.] * 9))

    def test_invalid_shape_negative_and_infinity(self):
        with self.assertRaises(ValidationError):
            nowcast_pm25([0.] * 11)
        with self.assertRaises(ValidationError):
            nowcast_pm25([-1.] + [10.] * 11)
        with self.assertRaises(ValidationError):
            nowcast_pm25([float('inf')] + [10.] * 11)

    def test_pm25_breakpoints_and_integer_level_boundaries(self):
        for concentration, index in [(0, 0), (25, 50), (50, 100), (80, 150),
                                     (150, 200), (250, 300), (350, 400),
                                     (500, 500), (700, 500)]:
            self.assertEqual(pm25_index(concentration), index)
        for index, level in [(0, 'Tốt'), (50, 'Tốt'), (51, 'Trung bình'),
                             (100, 'Trung bình'), (101, 'Kém'), (150, 'Kém'),
                             (151, 'Xấu'), (200, 'Xấu'), (201, 'Rất xấu'),
                             (300, 'Rất xấu'), (301, 'Nguy hại'), (500, 'Nguy hại')]:
            self.assertEqual(index_level(index), level)

    def test_forecast_ignores_future_observed_pm25(self):
        t = pd.Timestamp('2026-08-07T16:00:00+07:00')
        times = pd.date_range(t - pd.Timedelta(hours=10), t + pd.Timedelta(hours=1), freq='h')
        frame = pd.DataFrame({
            'datetime': times,
            'location': ['CMT8-3246311'] * len(times),
            'location_segment_id': ['segment-x'] * len(times),
            'pm2_5_ug_m3': [20.0] * 11 + [500.0],
        })
        a = forecast_aqi(frame, t, 30.0)
        frame.loc[frame.datetime == t + pd.Timedelta(hours=1), 'pm2_5_ug_m3'] = 0.0
        b = forecast_aqi(frame, t, 30.0)
        self.assertIsNotNone(a)
        self.assertEqual(a, b)
        self.assertEqual(a.valid_hours, 12)


if __name__ == '__main__':
    unittest.main()
