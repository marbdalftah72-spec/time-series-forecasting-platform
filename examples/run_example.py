"""Runnable example: auto-select a model for a synthetic seasonal series."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ts_forecast import ForecastConfig, ForecastingPipeline
from ts_forecast.synthetic import seasonal_series
from ts_forecast.reporting import ascii_chart

if __name__ == "__main__":
    series = seasonal_series(n=72, noise=2.0)
    print(ascii_chart(series.values, title="Seasonal series (72 months)"))
    result = ForecastingPipeline(ForecastConfig(horizon=12), auto_select=True).run(series)
    print("Chosen model:", result["chosen_model"])
    print(result["report_text"])
