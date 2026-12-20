import unittest, tempfile, os
from ts_forecast import statistics as st
from ts_forecast import preprocessing as pp
from ts_forecast.decomposition import decompose, deseasonalize, seasonal_strength, seasonal_indices
from ts_forecast.features import lag_features, rolling_features, calendar_features, build_feature_table
from ts_forecast.models import TimeSeries
from ts_forecast.persistence import save_series, load_series, save_series_csv, load_series_csv, parse_values_text, save_forecast, load_forecast
from ts_forecast.forecasting import holt
from ts_forecast.synthetic import seasonal_series
from ts_forecast.validation import validate_values, data_quality_report
from ts_forecast.errors import ValidationError

class TestStatistics(unittest.TestCase):
    def test_mean_median(self): self.assertEqual(st.mean([1,2,3]),2); self.assertEqual(st.median([1,3,2,4]),2.5)
    def test_variance_stdev(self): self.assertAlmostEqual(st.variance([2,4,4,4,5,5,7,9]),4); self.assertAlmostEqual(st.stdev([2,4,4,4,5,5,7,9]),2)
    def test_quantile_iqr(self): self.assertEqual(st.quantile([1,2,3,4],0.5),2.5); self.assertEqual(st.iqr([1,2,3,4]),1.5)
    def test_correlation(self): self.assertAlmostEqual(st.correlation([1,2,3],[2,4,6]),1)
    def test_autocorrelation_lag0(self): self.assertEqual(st.autocorrelation([1,2,3],0),1)
    def test_acf_length(self): self.assertEqual(len(st.acf(list(range(20)),5)),6)
    def test_regression(self):
        a,b,r2=st.linear_regression([0,1,2],[1,3,5]); self.assertEqual((a,b),(1,2)); self.assertEqual(r2,1)
    def test_describe_keys(self):
        d=st.describe([1,2,3]); self.assertEqual(d["count"],3); self.assertIn("q1",d)
    def test_skewness_symmetric(self): self.assertAlmostEqual(st.skewness([1,2,3,4,5]),0)

class TestPreprocessing(unittest.TestCase):
    def test_fill_linear(self): self.assertEqual(pp.fill_missing([1,None,3]),[1,2,3])
    def test_fill_forward(self): self.assertEqual(pp.fill_missing([1,None,None,4],"forward"),[1,1,1,4])
    def test_fill_mean(self): self.assertEqual(pp.fill_missing([2,None,4],"mean"),[2,3,4])
    def test_moving_average(self): self.assertEqual(pp.moving_average([1,2,3],2),[1,1.5,2.5])
    def test_difference(self): self.assertEqual(pp.difference([1,4,9]),[3,5])
    def test_log_exp_roundtrip(self):
        vals=[1.0,2.0,5.0]
        for a,b in zip(vals,pp.exp_transform(pp.log_transform(vals))): self.assertAlmostEqual(a,b)
    def test_log_rejects_nonpositive(self):
        with self.assertRaises(ValidationError): pp.log_transform([1,0])
    def test_minmax(self):
        scaled,lo,hi=pp.minmax_scale([0,5,10]); self.assertEqual(scaled,[0,0.5,1])
        self.assertEqual(pp.minmax_inverse(scaled,lo,hi),[0,5,10])
    def test_winsorize_clips(self):
        out=pp.winsorize([1]*10+[1000]); self.assertLess(max(out),1000)
    def test_detrend_flat(self):
        out=pp.detrend([0,2,4,6]); self.assertTrue(all(abs(v)<1e-9 for v in out))

class TestDecompositionFeatures(unittest.TestCase):
    def test_decompose_lengths(self):
        s=seasonal_series(72); d=decompose(s.values,12)
        self.assertEqual(len(d["trend"]),72); self.assertEqual(len(d["seasonal_indices"]),12)
    def test_seasonal_indices_centered(self):
        idx=seasonal_indices(seasonal_series(72).values,12); self.assertAlmostEqual(sum(idx),0,places=6)
    def test_seasonal_strength_high(self):
        self.assertGreater(seasonal_strength(seasonal_series(72,noise=0.1).values,12),0.8)
    def test_deseasonalize_length(self):
        self.assertEqual(len(deseasonalize(seasonal_series(48).values,12)),48)
    def test_lag_features(self):
        rows=lag_features([1,2,3,4,5],lags=(1,2)); self.assertEqual(rows[0]["lag_1"],2); self.assertEqual(rows[0]["target"],3)
    def test_rolling_features(self):
        rows=rolling_features([1,2,3],windows=(2,)); self.assertEqual(rows[2]["rolling_mean_2"],2.5)
    def test_calendar_features(self):
        rows=calendar_features(24,12); self.assertEqual(rows[12]["season_position"],0)
    def test_feature_table(self):
        table=build_feature_table(list(range(30)),lags=(1,2),windows=(3,),season_length=7)
        self.assertIn("target",table[0]); self.assertIn("sin",table[0])

class TestModelsPersistenceValidation(unittest.TestCase):
    def test_series_split(self):
        train,test=TimeSeries("x",list(range(10))).train_test_split(3)
        self.assertEqual(len(train),7); self.assertEqual(test.values,[7,8,9])
    def test_series_dict_roundtrip(self):
        s=TimeSeries("x",[1,2,3],frequency="daily")
        self.assertEqual(TimeSeries.from_dict(s.to_dict()).values,[1,2,3])
    def test_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,"s.json"); save_series(TimeSeries("x",[1,2,3]),p)
            self.assertEqual(load_series(p).name,"x")
    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,"s.csv"); save_series_csv(TimeSeries("x",[1.5,2.5]),p)
            self.assertEqual(load_series_csv(p).values,[1.5,2.5])
    def test_forecast_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,"f.json"); save_forecast(holt([1,2,3,4],2),p)
            self.assertEqual(load_forecast(p).horizon,2)
    def test_parse_values(self): self.assertEqual(parse_values_text("1, 2;3 4"),[1,2,3,4])
    def test_validate_rejects_bool(self):
        with self.assertRaises(ValidationError): validate_values([1,True])
    def test_quality_report(self):
        r=data_quality_report([5,5,5]); self.assertTrue(r["constant"]); self.assertIn("constant_series",r["issues"])

if __name__=="__main__": unittest.main()
