"""Synthetic-only tests. No runtime loaders, real data, checkpoints or pipelines."""
import unittest

import numpy as np
import pandas as pd

from app.core import (FEATURES, MODELING_LOCATION, PM25, ValidationError,
                      actual_next_hour, eligible_origins, local_timestamp,
                      parse_feature_csv, predict_checked, prepare_observations,
                      replay_features, segment_coordinates, time_features,
                      validate_features, validate_metrics, warning_level)


def observations():
    stamps=pd.date_range("2025-01-01",periods=32,freq="h",tz="Asia/Ho_Chi_Minh")
    frame=pd.DataFrame({"datetime":stamps,"location":MODELING_LOCATION,
                        "location_segment_id":"synthetic-segment",PM25:np.arange(32.)+10,
                        "temperature_c":27.,"latitude":10.,"longitude":106.})
    frame[FEATURES[0]]=frame[PM25]
    frame[FEATURES[1]]=frame[PM25].rolling(24,min_periods=18).mean()
    frame[FEATURES[2]]=frame.temperature_c
    for key in FEATURES[3:]:frame[key]=[time_features(t)[key] for t in stamps]
    return frame


class FakeModel:
    def predict(self,x):
        self.received=x.copy()
        return x.iloc[:,0].to_numpy()+1


class StreamlitPhaseOneTests(unittest.TestCase):
    def setUp(self):
        self.frame=observations()
        self.origin=self.frame.datetime.iloc[27]
        self.row=self.frame.iloc[[27]].copy()

    def test_exact_schema_and_order(self):
        expected=("pm2_5_ug_m3_input_causal","pm2_5_rolling24h_mean",
                  "temperature_c_input_causal","hour_sin","hour_cos","month_sin","month_cos")
        self.assertEqual(FEATURES,expected)
        model=FakeModel()
        predict_checked(model,self.row[list(reversed(self.row.columns))])
        self.assertEqual(tuple(model.received.columns),expected)
        self.assertEqual(model.received.shape,(1,7))

    def test_month_zero_based_and_timezone(self):
        january=time_features("2024-12-31T17:00:00Z")
        self.assertAlmostEqual(january["month_sin"],0)
        self.assertAlmostEqual(january["month_cos"],1)
        self.assertAlmostEqual(january["hour_cos"],1)
        feb=time_features("2025-02-01T00:00:00+07:00")
        self.assertAlmostEqual(feb["month_sin"],.5)

    def test_boundaries(self):
        expected=["Tốt","Trung bình","Kém","Xấu","Rất xấu","Nguy hại"]
        for value,label in zip([0,25,50,80,150,250],expected):
            with self.subTest(value=value):self.assertEqual(warning_level(value).label,label)
        for value,label in zip([25,50,80,150,250],expected[:-1]):
            self.assertEqual(warning_level(np.nextafter(float(value),-np.inf)).label,label)

    def test_invalid_warning_values(self):
        for value in [-1,np.nan,np.inf,-np.inf,None,"invalid"]:
            with self.subTest(value=value),self.assertRaises(ValidationError):warning_level(value)

    def test_invalid_feature_values(self):
        for value in [-1,np.nan,np.inf,"invalid",True]:
            row=self.row.copy();row[FEATURES[0]]=value
            with self.subTest(value=value),self.assertRaises(ValidationError):validate_features(row)

    def test_negative_temperature_is_valid(self):
        row=self.row.copy();row[FEATURES[2]]=-5
        self.assertEqual(validate_features(row).iloc[0,2],-5)

    def test_wrong_month_and_invalid_cycle_rejected(self):
        row=self.row.copy();row["month_sin"]=.5;row["month_cos"]=np.sqrt(3)/2
        with self.assertRaises(ValidationError):validate_features(row)
        row=self.row.copy();row["hour_sin"]=3
        with self.assertRaises(ValidationError):validate_features(row)

    def test_csv_missing_feature(self):
        payload=self.row.drop(columns=FEATURES[0]).to_csv(index=False).encode()
        with self.assertRaises(ValidationError):parse_feature_csv(payload)

    def test_csv_roundtrip_and_extra_target_ignored(self):
        row=self.row.assign(target_pm2_5_next_hour=-999)
        original,x=parse_feature_csv(row.to_csv(index=False).encode("utf-8-sig"))
        self.assertEqual(len(original),1)
        self.assertEqual(tuple(x.columns),FEATURES)

    def test_bad_csv(self):
        for payload in [b"",b"a,a\n1,2",b"\xff",b"a,b\n1,2,3"]:
            with self.subTest(payload=payload),self.assertRaises(ValidationError):parse_feature_csv(payload)

    def test_no_future_or_target_dependency(self):
        before=replay_features(self.frame,self.origin)
        changed=self.frame.copy()
        changed.loc[changed.datetime>self.origin,[PM25,*FEATURES]]=999999
        changed["target_pm2_5_next_hour"]=np.nan
        after=replay_features(changed,self.origin)
        pd.testing.assert_frame_equal(before,after)
        np.testing.assert_array_equal(predict_checked(FakeModel(),before),predict_checked(FakeModel(),after))
        truncated=self.frame.loc[self.frame.datetime<=self.origin]
        pd.testing.assert_frame_equal(before,replay_features(truncated,self.origin))

    def test_actual_exact_next_hour_same_segment_only(self):
        self.assertEqual(actual_next_hour(self.frame,self.origin),38.)
        changed=self.frame.copy();changed.loc[28,"location_segment_id"]="other"
        self.assertIsNone(actual_next_hour(changed,self.origin))
        self.assertIsNone(actual_next_hour(self.frame.drop(index=28),self.origin))
        changed=self.frame.copy();changed.loc[28,PM25]=-1
        self.assertIsNone(actual_next_hour(changed,self.origin))

    def test_candidate_does_not_require_actual(self):
        truncated=self.frame.loc[self.frame.datetime<=self.origin]
        self.assertIn(self.origin,eligible_origins(truncated).datetime.tolist())
        self.assertIsNone(actual_next_hour(truncated,self.origin))

    def test_causal_fill_two_hours_allowed_three_rejected(self):
        changed=self.frame.copy();changed.loc[[26,27],PM25]=np.nan
        changed.loc[27,FEATURES[0]]=changed.loc[25,PM25]
        changed.loc[27,FEATURES[1]]=changed.loc[4:27,PM25].mean()
        replay_features(changed,self.origin)
        changed.loc[25,PM25]=np.nan
        with self.assertRaises(ValidationError):replay_features(changed,self.origin)

    def test_rolling_requires_eighteen_real_observations(self):
        changed=self.frame.copy();changed.loc[4:10,PM25]=np.nan
        with self.assertRaises(ValidationError):replay_features(changed,self.origin)

    def test_missing_timestamp_not_row_based(self):
        changed=self.frame.drop(index=[25,26,27])
        # The next row is 28; it is not a replacement observation at hour 27.
        with self.assertRaises(ValidationError):replay_features(changed,self.origin)
        changed=self.frame.drop(index=[25,26]);changed.loc[27,PM25]=np.nan
        with self.assertRaises(ValidationError):replay_features(changed,self.origin)

    def test_saved_feature_mismatch_and_mixed_segment_rejected(self):
        changed=self.frame.copy();changed.loc[27,FEATURES[1]]+=1
        with self.assertRaises(ValidationError):replay_features(changed,self.origin)
        changed=self.frame.copy();changed.loc[0,"location_segment_id"]="other"
        with self.assertRaises(ValidationError):replay_features(changed,self.origin)

    def test_invalid_outputs_never_clipped(self):
        for value in [-1,np.nan,np.inf]:
            class BadModel:
                def predict(self,x):return np.full(len(x),value)
            with self.subTest(value=value),self.assertRaises(ValidationError):predict_checked(BadModel(),self.row)
        class WrongShape:
            def predict(self,x):return np.ones((len(x),1))
        with self.assertRaises(ValidationError):predict_checked(WrongShape(),self.row)

    def test_timestamp_requires_timezone_and_whole_hour(self):
        for value in ["2025-01-01 00:00","2025-01-01T00:01:00Z",None]:
            with self.subTest(value=value),self.assertRaises(ValidationError):local_timestamp(value)

    def test_duplicate_observations_rejected(self):
        self.assertEqual(len(prepare_observations(self.frame)),32)
        with self.assertRaises(ValidationError):prepare_observations(pd.concat([self.frame,self.row]))

    def test_coordinates_only_consistent_valid_segment(self):
        self.assertEqual(segment_coordinates(self.frame),(10.,106.))
        changed=self.frame.copy();changed.loc[0,"latitude"]=11
        self.assertIsNone(segment_coordinates(changed))
        changed["latitude"]=100
        self.assertIsNone(segment_coordinates(changed))

    def test_metrics_contract_allows_negative_r2(self):
        metrics=pd.DataFrame({"Model":["Persistence"],**{f"{s}_{m}":[-0.2 if m=="R2" else 2.] for s in ["Val","Test"] for m in ["RMSE","MAE","R2"]}})
        self.assertEqual(validate_metrics(metrics).Test_R2.iloc[0],-.2)
        metrics["Test_RMSE"]=-1
        with self.assertRaises(ValidationError):validate_metrics(metrics)


if __name__=="__main__":unittest.main()
