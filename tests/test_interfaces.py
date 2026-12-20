import unittest, json, io, contextlib
from ts_forecast import api
from ts_forecast.cli import main
from ts_forecast.pipeline import ForecastingPipeline
from ts_forecast.config import ForecastConfig
from ts_forecast.models import TimeSeries
from ts_forecast.reporting import text_report, markdown_report, html_report, ascii_chart
from ts_forecast.forecasting import holt
from ts_forecast.synthetic import seasonal_series

VALUES=seasonal_series(72,noise=1).values

class TestApi(unittest.TestCase):
    def test_health(self): self.assertTrue(api.dispatch("GET /health")["ok"])
    def test_models(self): self.assertIn("holt",api.dispatch("GET /models")["data"]["models"])
    def test_forecast_route(self):
        r=api.dispatch("POST /forecast",{"values":VALUES,"config":{"model":"holt","horizon":4}})
        self.assertTrue(r["ok"]); self.assertEqual(len(r["data"]["values"]),4)
    def test_forecast_error_envelope(self):
        r=api.dispatch("POST /forecast",{"values":[1],"config":{"model":"holt","horizon":4}})
        self.assertFalse(r["ok"]); self.assertIn("message",r["error"])
    def test_unknown_route(self): self.assertFalse(api.dispatch("GET /nope")["ok"])
    def test_compare_route(self):
        r=api.dispatch("POST /compare",{"values":VALUES,"horizon":6})
        self.assertTrue(r["ok"]); self.assertIsNotNone(r["data"]["best"])
    def test_describe_route(self):
        r=api.dispatch("POST /describe",{"values":VALUES}); self.assertEqual(r["data"]["summary"]["count"],72)
    def test_anomalies_route(self): self.assertTrue(api.dispatch("POST /anomalies",{"values":VALUES})["ok"])
    def test_decompose_route(self): self.assertTrue(api.dispatch("POST /decompose",{"values":VALUES})["ok"])
    def test_pipeline_route(self):
        r=api.dispatch("POST /pipeline",{"values":VALUES,"config":{"horizon":6},"auto_select":True})
        self.assertTrue(r["ok"]); self.assertIn("chosen_model",r["data"])
    def test_response_json_serializable(self):
        json.dumps(api.dispatch("POST /forecast",{"values":VALUES,"config":{"horizon":3}}))

class TestPipelineReportingCli(unittest.TestCase):
    def test_pipeline_auto_select(self):
        result=ForecastingPipeline(ForecastConfig(horizon=6),auto_select=True).run(TimeSeries("s",VALUES))
        self.assertIn(result["chosen_model"],api.list_models()["data"]["models"])
        self.assertIn("report_markdown",result)
    def test_pipeline_fixed_model(self):
        result=ForecastingPipeline(ForecastConfig(model="ses",horizon=3)).run(VALUES)
        self.assertEqual(result["chosen_model"],"ses")
    def test_reports_contain_model(self):
        s=TimeSeries("demo",VALUES); f=holt(VALUES,4)
        self.assertIn("holt",text_report(s,f)); self.assertIn("holt",markdown_report(s,f))
        self.assertIn("<table>",html_report(s,f))
    def test_ascii_chart(self): self.assertIn("min=",ascii_chart(VALUES))
    def test_cli_models(self):
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf): code=main(["models"])
        self.assertEqual(code,0); self.assertIn("holt_winters",buf.getvalue())
    def test_cli_forecast_values(self):
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            code=main(["forecast","--values","10,12,13,15,14,16,18","--model","holt","--horizon","3"])
        self.assertEqual(code,0); self.assertIn("Forecast",buf.getvalue())
    def test_cli_demo(self):
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf): code=main(["demo","--horizon","6"])
        self.assertEqual(code,0); self.assertIn("Model:",buf.getvalue())
    def test_cli_compare_json(self):
        buf=io.StringIO()
        vals=",".join(str(v) for v in VALUES)
        with contextlib.redirect_stdout(buf): code=main(["compare","--values",vals,"--horizon","6"])
        self.assertEqual(code,0); self.assertTrue(json.loads(buf.getvalue())["ok"])

if __name__=="__main__": unittest.main()
