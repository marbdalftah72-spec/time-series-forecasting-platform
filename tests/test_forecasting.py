import unittest
from ts_forecast.forecasting import (naive, seasonal_naive, mean_forecast, drift,
    moving_average_forecast, ses, holt, holt_winters, linear_trend, ar_forecast, forecast)
from ts_forecast.config import ForecastConfig
from ts_forecast.synthetic import seasonal_series, trend_series, ar_series
from ts_forecast.errors import ValidationError

class TestBaselines(unittest.TestCase):
    def test_naive_repeats_last(self): self.assertEqual(naive([1,2,3],3).values,[3,3,3])
    def test_seasonal_naive(self): self.assertEqual(seasonal_naive([1,2,3,4,5,6],4,season_length=3).values,[4,5,6,4])
    def test_mean(self): self.assertEqual(mean_forecast([2,4,6],2).values,[4,4])
    def test_drift_linear(self): self.assertEqual(drift([0,10,20],2).values,[30,40])
    def test_moving_average(self): self.assertEqual(moving_average_forecast([1,2,3,4],2,window=2).values,[3.5,3.5])
    def test_intervals_bracket(self):
        f=holt([10,12,13,15,14,16,18],4)
        for lo,v,hi in zip(f.lower,f.values,f.upper): self.assertLessEqual(lo,v); self.assertLessEqual(v,hi)
    def test_invalid_horizon(self):
        with self.assertRaises(ValidationError): naive([1,2],0)
    def test_too_short(self):
        with self.assertRaises(Exception): naive([1],2)
    def test_non_finite_rejected(self):
        with self.assertRaises(ValidationError): naive([1,float("nan")],2)

class TestSmoothing(unittest.TestCase):
    def test_ses_constant(self): self.assertAlmostEqual(ses([5]*10,3).values[0],5)
    def test_ses_alpha_one_is_naive(self): self.assertAlmostEqual(ses([1,2,9],1,alpha=1.0).values[0],9)
    def test_holt_tracks_trend(self):
        f=holt(trend_series(30,slope=2).values,3)
        self.assertGreater(f.values[-1],f.values[0])
        self.assertAlmostEqual(f.values[0],100+2*30,delta=3)
    def test_holt_winters_seasonal(self):
        s=seasonal_series(72,noise=0)
        f=holt_winters(s.values,12,season_length=12)
        self.assertEqual(len(f.values),12)
        self.assertGreater(max(f.values)-min(f.values),10)
    def test_holt_winters_needs_two_seasons(self):
        with self.assertRaises(Exception): holt_winters([1]*15,3,season_length=12)
    def test_linear_trend_exact(self):
        f=linear_trend([3,5,7,9],2); self.assertAlmostEqual(f.values[0],11); self.assertAlmostEqual(f.values[1],13)
    def test_ar_recovers(self):
        s=ar_series(200,phi=0.8,noise=0.5)
        f=ar_forecast(s.values,5,order=1)
        self.assertEqual(len(f.values),5)
        self.assertAlmostEqual(f.params["coefficients"][1],0.8,delta=0.15)

class TestDispatch(unittest.TestCase):
    def test_all_models_run(self):
        s=seasonal_series(60,noise=1).values
        for m in ("naive","seasonal_naive","mean","drift","moving_average","ses","holt","holt_winters","linear_trend","ar","ensemble"):
            f=forecast(s,ForecastConfig(model=m,horizon=6,season_length=12))
            self.assertEqual(len(f.values),6,m)
    def test_unknown_model_config(self):
        with self.assertRaises(ValidationError): ForecastConfig(model="nope")
    def test_config_json_roundtrip(self):
        c=ForecastConfig(model="ses",horizon=5)
        self.assertEqual(ForecastConfig.from_json(c.to_json()).model,"ses")

if __name__=="__main__": unittest.main()
