import unittest
from ts_forecast import metrics
from ts_forecast.backtesting import rolling_origin_splits, backtest, compare_models, holdout_evaluation
from ts_forecast.config import ForecastConfig
from ts_forecast.synthetic import seasonal_series, trend_series
from ts_forecast.anomaly import zscore_anomalies, iqr_anomalies, mad_anomalies, jump_anomalies, detect_anomalies
from ts_forecast.ensemble import combine, ensemble_forecast
from ts_forecast.forecasting import naive, drift
from ts_forecast.intervals import normal_intervals, quantile_intervals, conformal_intervals

class TestMetrics(unittest.TestCase):
    def test_mae(self): self.assertEqual(metrics.mae([1,2],[2,4]),1.5)
    def test_rmse(self): self.assertAlmostEqual(metrics.rmse([1,2],[2,4]),(2.5)**0.5)
    def test_mape(self): self.assertAlmostEqual(metrics.mape([100,200],[110,180]),10)
    def test_smape_zero(self): self.assertEqual(metrics.smape([0],[0]),0)
    def test_bias_sign(self): self.assertGreater(metrics.bias([1,1],[2,2]),0)
    def test_mase_naive_scale(self): self.assertAlmostEqual(metrics.mase([12],[11],[10,11],1),1.0)
    def test_r2_perfect(self): self.assertEqual(metrics.r_squared([1,2,3],[1,2,3]),1)
    def test_coverage(self): self.assertEqual(metrics.coverage([5,50],[0,0],[10,10]),0.5)
    def test_evaluate_keys(self):
        out=metrics.evaluate([1,2,3],[1,2,4],train=[0,1])
        for k in ("mae","rmse","mape","smape","mase","r2"): self.assertIn(k,out)
    def test_length_mismatch(self):
        with self.assertRaises(Exception): metrics.mae([1],[1,2])

class TestBacktesting(unittest.TestCase):
    def test_splits(self): self.assertEqual(rolling_origin_splits(20,5,10,5),[(10,15),(15,20)])
    def test_backtest_runs(self):
        bt=backtest(trend_series(40).values,ForecastConfig(model="drift",horizon=4))
        self.assertGreater(bt["n_folds"],0); self.assertIn("rmse",bt["aggregate"])
    def test_compare_ranks(self):
        out=compare_models(seasonal_series(72,noise=1).values,horizon=6,season_length=12)
        self.assertIsNotNone(out["best"]); self.assertEqual(out["ranking"][0],out["best"])
    def test_holdout(self):
        out=holdout_evaluation(trend_series(30).values,ForecastConfig(model="linear_trend",horizon=5))
        self.assertEqual(len(out["actual"]),5); self.assertLess(out["metrics"]["mae"],1)

class TestAnomalyEnsembleIntervals(unittest.TestCase):
    def test_zscore_finds_spike(self):
        vals=[10.0]*20+[100.0]
        self.assertTrue(any(a["index"]==20 for a in zscore_anomalies(vals,2.0)))
    def test_iqr_finds_spike(self):
        vals=[10,11,9,10,11,9,10,200]
        self.assertTrue(any(a["index"]==7 for a in iqr_anomalies(vals)))
    def test_mad(self):
        vals=[10,11,9,10,11,9,10,11,9,500]
        self.assertTrue(mad_anomalies(vals))
    def test_jump(self):
        self.assertTrue(jump_anomalies([1,1,1,1,50],threshold=10))
    def test_detect_dispatch(self):
        self.assertIsInstance(detect_anomalies([1,2,3,100],"iqr"),list)
    def test_combine_mean(self):
        out=combine([naive([1,2,10],2),drift([0,10,20],2)])
        self.assertEqual(out.values,[20,25])
    def test_ensemble_runs(self):
        f=ensemble_forecast(seasonal_series(48).values,ForecastConfig(horizon=4))
        self.assertEqual(len(f.values),4); self.assertTrue(f.lower)
    def test_intervals_order(self):
        for fn in (normal_intervals,quantile_intervals,conformal_intervals):
            lo,hi=fn([10,10],[-2,-1,0,1,2])
            self.assertTrue(all(a<=10<=b for a,b in zip(lo,hi)))

if __name__=="__main__": unittest.main()
