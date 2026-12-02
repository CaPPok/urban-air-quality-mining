"""Phase 2: synthetic fixtures/fake resources only; never read real artifacts."""
import contextlib
import importlib
import io
import json
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from app.core import FEATURES, PM25, MODELING_LOCATION, ValidationError, time_features, parse_feature_csv
from app.aqi import forecast_aqi, nowcast_pm25, pm25_index, index_level
from app.analytics import temporal_heatmap, validate_classification, validate_confusion, confusion_table, CM_COLUMNS
from app.comparison import run_forecasts, selected_models
from app.lstm import LSTMHandle, sequence_features, validate_config, validate_scalers


def history():
    dates = pd.date_range("2025-02-01", periods=40, freq="h", tz="Asia/Ho_Chi_Minh")
    frame = pd.DataFrame({"datetime": dates, "location": MODELING_LOCATION,
                          "location_segment_id": "synthetic", PM25: np.arange(40.)+10,
                          "temperature_c": 25.})
    frame[FEATURES[0]] = frame[PM25]
    frame[FEATURES[1]] = frame[PM25].rolling(24, min_periods=18).mean()
    frame[FEATURES[2]] = frame.temperature_c
    for key in FEATURES[3:]:
        frame[key] = [time_features(t)[key] for t in dates]
    return frame


def config():
    return dict(input_dim=7, hidden_dim=64, num_layers=2, dropout=.2, seq_len=6, features=list(FEATURES))


class FakeTensor:
    def __init__(self, values): self.values = np.asarray(values)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.values


class FakeTorch:
    float32 = np.float32
    def __init__(self): self.in_no_grad = False
    @contextlib.contextmanager
    def no_grad(self):
        self.in_no_grad = True
        try: yield
        finally: self.in_no_grad = False
    def as_tensor(self, values, dtype, device):
        assert self.in_no_grad and device == "cpu" and dtype == np.float32
        self.tensor = FakeTensor(np.asarray(values, dtype=dtype))
        return self.tensor


class XScaler:
    n_features_in_ = 7
    feature_names_in_ = np.array(FEATURES)
    def transform(self, values):
        self.received = values.copy()
        return values.to_numpy() * 2


class YScaler:
    n_features_in_ = 1
    def inverse_transform(self, values):
        self.received = values.copy()
        return values * 10 + 3


class FakeLSTM:
    def eval(self): self.evaluating = True; return self
    def __call__(self, tensor):
        assert self.evaluating
        self.received = tensor.values.copy()
        return FakeTensor([2.])


class XGB:
    def predict(self, x):
        self.received = x.copy()
        return np.full(len(x), 23.)


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.frame = history()
        self.origin = self.frame.datetime.iloc[30]

    def test_exact_six_hours_and_feature_order(self):
        x = sequence_features(self.frame, self.origin)
        self.assertEqual(x.shape, (6, 7))
        self.assertEqual(tuple(x.columns), FEATURES)
        self.assertEqual(x.index.tolist(), list(range(25, 31)))

    def test_missing_hour_rejected(self):
        with self.assertRaisesRegex(ValidationError, "Không đủ dữ liệu liên tục"):
            sequence_features(self.frame.drop(index=28), self.origin)

    def test_mixed_segment_or_location_rejected(self):
        for column in ("location", "location_segment_id"):
            changed = self.frame.copy(); changed.loc[28, column] = "other"
            with self.subTest(column=column), self.assertRaises(ValidationError):
                sequence_features(changed, self.origin)

    def test_missing_feature_rejected(self):
        changed = self.frame.copy(); changed.loc[28, FEATURES[1]] = np.nan
        with self.assertRaises(ValidationError): sequence_features(changed, self.origin)

    def test_duplicate_hour_rejected(self):
        with self.assertRaises(ValidationError):
            sequence_features(pd.concat([self.frame, self.frame.iloc[[28]]]), self.origin)

    def test_no_future_or_target_dependency(self):
        expected = sequence_features(self.frame, self.origin)
        changed = self.frame.copy()
        changed.loc[changed.datetime > self.origin, [PM25, *FEATURES]] = 9999
        changed["target_pm2_5_next_hour"] = -9999
        pd.testing.assert_frame_equal(expected, sequence_features(changed, self.origin))
        pd.testing.assert_frame_equal(expected, sequence_features(self.frame.iloc[:31], self.origin))

    def test_last_available_window_included(self):
        last = self.frame.datetime.iloc[-1]
        self.assertEqual(sequence_features(self.frame, last).index[-1], 39)

    def test_config_from_file_contract(self):
        alternate = config(); alternate.update(hidden_dim=16, num_layers=1, dropout=.1)
        self.assertEqual(validate_config(alternate)["hidden_dim"], 16)
        for key, value in [("features", list(reversed(FEATURES))), ("seq_len", 7),
                           ("input_dim", 8), ("dropout", float("nan")), ("hidden_dim", True)]:
            wrong = config(); wrong[key] = value
            with self.subTest(key=key), self.assertRaises(ValidationError): validate_config(wrong)
        with self.assertRaises(ValidationError): validate_config({})

    def test_lstm_tensor_scaler_direction_and_no_grad(self):
        torch = FakeTorch(); model = FakeLSTM(); sx, sy = XScaler(), YScaler()
        handle = LSTMHandle(model, sx, sy, config())
        x = sequence_features(self.frame, self.origin)
        with patch.dict(sys.modules, {"torch": torch}):
            value = handle.predict_sequence(x)
        self.assertEqual(value, 23.)
        self.assertEqual(model.received.shape, (1, 6, 7))
        self.assertEqual(model.received.dtype, np.float32)
        pd.testing.assert_frame_equal(sx.received, x.astype(float))
        np.testing.assert_allclose(model.received[0], x.to_numpy()*2, rtol=1e-6)
        np.testing.assert_array_equal(sy.received, [[2.]])
        self.assertFalse(torch.in_no_grad)

    def test_bad_scaler_metadata(self):
        sx = XScaler(); sx.feature_names_in_ = list(reversed(FEATURES))
        with self.assertRaises(ValidationError): validate_scalers(sx, YScaler())
        sx = XScaler(); sx.n_features_in_ = 8
        with self.assertRaises(ValidationError): validate_scalers(sx, YScaler())

    def test_bad_inverse_outputs_rejected(self):
        for output in [np.array([[-1.]]), np.array([[np.nan]]), np.array([[np.inf]]), np.ones(1)]:
            sy = YScaler(); sy.inverse_transform = Mock(return_value=output)
            handle = LSTMHandle(FakeLSTM(), XScaler(), sy, config())
            with self.subTest(output=output), patch.dict(sys.modules, {"torch": FakeTorch()}), self.assertRaises(ValidationError):
                handle.predict_sequence(sequence_features(self.frame, self.origin))

    def test_comparison_same_target_actual_and_aqi(self):
        handle = LSTMHandle(FakeLSTM(), XScaler(), YScaler(), config()); xgb = XGB()
        with patch.dict(sys.modules, {"torch": FakeTorch()}):
            result = run_forecasts(self.frame, self.origin, {"XGBoost": xgb, "LSTM": handle})
        self.assertEqual(result.target, self.origin+pd.Timedelta(hours=1))
        self.assertEqual(result.predictions, {"XGBoost":23., "LSTM":23.})
        self.assertEqual(result.aqi["XGBoost"], result.aqi["LSTM"])
        self.assertEqual(result.actual, 41.)
        self.assertEqual(xgb.received.shape, (1,7))
        self.assertEqual(tuple(xgb.received.columns), FEATURES)

    def test_missing_lstm_does_not_block_xgb(self):
        result = run_forecasts(self.frame, self.origin, {"XGBoost": XGB(), "LSTM":None})
        self.assertEqual(result.predictions, {"XGBoost":23.})
        self.assertIn("LSTM", result.errors)

    def test_gap_only_blocks_lstm(self):
        frame = self.frame.drop(index=28)
        # Restore the stored rolling feature to match the retained RAW window.
        frame.loc[30, FEATURES[1]] = frame.loc[7:30, PM25].mean()
        handle = LSTMHandle(FakeLSTM(), XScaler(), YScaler(), config())
        result = run_forecasts(frame, self.origin, {"XGBoost":XGB(), "LSTM":handle})
        self.assertIn("XGBoost", result.predictions)
        self.assertIn("LSTM", result.errors)

    def test_missing_xgb_does_not_block_lstm(self):
        handle = LSTMHandle(FakeLSTM(), XScaler(), YScaler(), config())
        with patch.dict(sys.modules, {"torch":FakeTorch()}):
            result = run_forecasts(self.frame, self.origin, {"XGBoost":None, "LSTM":handle})
        self.assertEqual(result.predictions, {"LSTM":23.})

    def test_modes_and_old_csv_contract(self):
        self.assertEqual(selected_models("XGBoost"), ("XGBoost",))
        self.assertEqual(selected_models("LSTM"), ("LSTM",))
        self.assertEqual(selected_models("So sánh hai mô hình"), ("XGBoost","LSTM"))
        with self.assertRaises(ValueError): selected_models("other")
        original, x = parse_feature_csv(self.frame.iloc[[30]][list(FEATURES)].to_csv(index=False).encode())
        self.assertEqual(x.shape, (1,7))


class AQITests(unittest.TestCase):
    def test_table_two_breakpoints(self):
        for concentration, expected in [(0,0),(25,50),(50,100),(80,150),(150,200),(250,300),(350,400),(500,500),(700,500)]:
            with self.subTest(c=concentration): self.assertEqual(pm25_index(concentration),expected)

    def test_interpolation_rounding_and_levels(self):
        self.assertEqual(pm25_index(12.5),25)
        self.assertEqual(pm25_index(20.3),41)
        self.assertEqual(pm25_index(.25),1)  # explicit half-up
        for value, label in [(0,"Tốt"),(50,"Tốt"),(51,"Trung bình"),(100,"Trung bình"),
                             (101,"Kém"),(150,"Kém"),(151,"Xấu"),(200,"Xấu"),
                             (201,"Rất xấu"),(300,"Rất xấu"),(301,"Nguy hại"),(500,"Nguy hại")]:
            self.assertEqual(index_level(value),label)

    def test_full_history_and_constant_zero(self):
        self.assertEqual(nowcast_pm25([0.]*12),0.)
        self.assertAlmostEqual(nowcast_pm25([35.]*12),35.)

    def test_official_example(self):
        oldest=[26.9,24.7,20.5,23.5,19.5,16.5,19.,16.5,20.3,22.4,19.6,20.6]
        self.assertAlmostEqual(nowcast_pm25(oldest[::-1]),20.3,delta=.1)
        self.assertEqual(pm25_index(nowcast_pm25(oldest[::-1])),41)

    def test_missing_slots_keep_original_weights(self):
        values=[100.,np.nan,50.]+[np.nan]*9
        self.assertAlmostEqual(nowcast_pm25(values),(100+.25*50)/1.25)
        self.assertIsNone(nowcast_pm25([100.,np.nan,np.nan]+[50.]*9))
        self.assertAlmostEqual(nowcast_pm25([np.nan,50.,50.]+[np.nan]*9),50.)

    def test_invalid_raw_values_and_shapes(self):
        for invalid in [-1.,np.inf,-np.inf]:
            with self.assertRaises(ValidationError): nowcast_pm25([invalid]+[20.]*11)
        for invalid in [-1.,np.nan,np.inf]:
            with self.assertRaises(ValidationError): pm25_index(invalid)
        with self.assertRaises(ValidationError): nowcast_pm25([20.]*11)
        self.assertIsNone(nowcast_pm25([np.nan]*12))

    def test_causality_and_timezone(self):
        frame=history(); origin=frame.datetime.iloc[30]
        before=forecast_aqi(frame,origin,23.)
        frame.loc[frame.datetime>origin,PM25]=99999
        frame["target_pm2_5_next_hour"]=9999
        self.assertEqual(before,forecast_aqi(frame,origin.tz_convert("UTC"),23.))
        self.assertEqual(before,forecast_aqi(frame.iloc[:31],origin,23.))
        self.assertEqual(before.valid_hours,12)
        with self.assertRaises(ValidationError): forecast_aqi(frame,origin.tz_localize(None),23.)

    def test_insufficient_history_no_good_fallback(self):
        frame=history(); origin=frame.datetime.iloc[30]
        frame.loc[[29,30],PM25]=np.nan
        self.assertIsNone(forecast_aqi(frame,origin,0.))

    def test_only_one_recent_raw_needed_with_forecast(self):
        frame=history().iloc[[30]]
        estimate=forecast_aqi(frame,frame.datetime.iloc[0],40.)
        self.assertEqual(estimate.valid_hours,2)
        self.assertEqual(estimate.nowcast,40.)

    def test_does_not_borrow_other_segment(self):
        frame=history(); origin=frame.datetime.iloc[30]
        frame.loc[30,PM25]=np.nan
        frame.loc[29,"location_segment_id"]="other"
        self.assertIsNone(forecast_aqi(frame,origin,10.))


class AnalyticsTests(unittest.TestCase):
    def test_heatmap_missing_is_nan_zero_is_zero_and_raw_only(self):
        frame=history().drop(index=4)
        frame.loc[3,PM25]=np.nan; frame.loc[5,PM25]=0
        table=temporal_heatmap(frame)
        self.assertTrue(pd.isna(table.loc["2025-02-01",3]))
        self.assertTrue(pd.isna(table.loc["2025-02-01",4]))
        self.assertEqual(table.loc["2025-02-01",5],0)
        self.assertTrue(pd.isna(table.loc["2025-02-02",23]))
        self.assertEqual(list(table.columns),list(range(24)))

    def test_heatmap_timezone(self):
        frame=history(); expected=temporal_heatmap(frame)
        frame["datetime"]=frame.datetime.dt.tz_convert("UTC")
        pd.testing.assert_frame_equal(expected,temporal_heatmap(frame))

    def test_heatmap_preserves_empty_days_at_selected_boundaries(self):
        frame=history()
        table=temporal_heatmap(frame,"2025-01-31","2025-02-03")
        self.assertTrue(table.loc["2025-01-31"].isna().all())
        self.assertTrue(table.loc["2025-02-03"].isna().all())
        self.assertEqual(len(table),4)

    def test_heatmap_refuses_multiple_segments(self):
        frame=history(); frame.loc[1,"location_segment_id"]="other"
        with self.assertRaises(ValidationError):temporal_heatmap(frame)

    def test_classification_schema(self):
        frame=pd.DataFrame({"Model":["Synthetic"],"Approach":["Direct Multiclass"],"Accuracy":[.8],"Macro_F1":[.4]})
        self.assertEqual(validate_classification(frame).Macro_F1.iloc[0],.4)
        frame["Accuracy"]=1.1
        with self.assertRaises(ValidationError):validate_classification(frame)

    def test_confusion_preserves_missing_cells(self):
        frame=pd.DataFrame({"True_Label":["a","b"],"Pred_Label":["a","b"],**{c:[2,0] for c in CM_COLUMNS}})
        table=confusion_table(frame,CM_COLUMNS[0])
        self.assertTrue(pd.isna(table.loc["a","b"]))
        self.assertEqual(table.loc["b","b"],0)
        frame[CM_COLUMNS[0]]=-1
        with self.assertRaises(ValidationError):validate_confusion(frame)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        stub=types.ModuleType("streamlit")
        stub.cache_data=lambda **kw:lambda fn:fn
        stub.cache_resource=lambda **kw:lambda fn:fn
        self.modules=patch.dict(sys.modules,{"streamlit":stub})
        self.modules.start()
        sys.modules.pop("app.runtime",None)
        self.runtime=importlib.import_module("app.runtime")

    def tearDown(self):
        sys.modules.pop("app.runtime",None)
        self.modules.stop()

    def test_cpu_loader_uses_config_safe_weights_and_eval(self):
        model=Mock(); model.eval.return_value=model
        constructor=Mock(return_value=model)
        state={"synthetic_weight":1}
        def fake_load(path,map_location,weights_only):
            self.assertEqual(map_location,"cpu"); self.assertIs(weights_only,True)
            return state
        torch=types.SimpleNamespace(load=fake_load)
        joblib=types.SimpleNamespace(load=Mock(side_effect=[XScaler(),YScaler()]))
        cfg=config();cfg.update(hidden_dim=16,num_layers=1,dropout=.1)
        config_path=Mock();config_path.open.return_value=io.StringIO(json.dumps(cfg))
        with patch.dict(sys.modules,{"torch":torch,"joblib":joblib,
                        "src.air_quality_mining.models":types.SimpleNamespace(LSTMRegressor=constructor)}), \
                patch.object(self.runtime,"LSTM_CONFIG_PATH",config_path):
            loaded=self.runtime.read_lstm(((0,0),)*4)
        constructor.assert_called_once_with(input_dim=7,hidden_dim=16,num_layers=1,dropout=.1)
        model.load_state_dict.assert_called_once_with(state,strict=True)
        model.to.assert_called_once_with("cpu")
        model.eval.assert_called_once()
        self.assertEqual(loaded.config["hidden_dim"],16)


if __name__ == "__main__": unittest.main()
