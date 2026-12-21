# Time Series Forecasting Platform

A dependency-free time series forecasting platform written in pure
Python (standard library only, Python 3.9+). It covers a forecasting workflow: data validation and quality checks,
preprocessing, decomposition, eleven forecasting models, prediction
intervals, rolling-origin backtesting with automatic model selection,
anomaly detection, feature engineering, persistence, reporting, a CLI, and
an API-like dict-in/dict-out interface that can be mounted behind a web
framework.

## Features

- **Models**: naive, seasonal naive, mean, drift, moving average, simple
  exponential smoothing (SES), Holt linear trend, Holt-Winters seasonal,
  OLS linear trend, autoregressive AR(p) via normal equations, and an
  ensemble combiner (mean / median / trimmed mean).
- **Prediction intervals**: normal (residual sigma, widening with horizon),
  empirical quantile, and split-conformal intervals.
- **Backtesting**: rolling-origin evaluation, holdout evaluation, and
  `compare_models` ranking every model by backtest RMSE for automatic
  selection.
- **Metrics**: MAE, RMSE, MAPE, sMAPE, MASE, bias, R², directional
  accuracy, interval coverage and width.
- **Diagnostics**: descriptive statistics, ACF, skewness/kurtosis, classical
  additive/multiplicative decomposition, seasonal strength.
- **Anomaly detection**: z-score, IQR fences, MAD, jump, and residual methods.
- **Preprocessing**: missing-value imputation (linear/forward/mean/median),
  smoothing, differencing, percent change, log/sqrt transforms, scaling,
  winsorizing, detrending.
- **Features**: lag, rolling, expanding, and Fourier calendar features for
  supervised framing.
- **Persistence**: JSON and CSV save/load for series, forecasts, and results.
- **Reporting**: plain-text, Markdown, and standalone HTML reports plus an
  ASCII chart.
- **Interfaces**: a CLI (`python -m ts_forecast ...`) and an API-like
  layer (`ts_forecast.api.dispatch("POST /forecast", payload)`) returning a
  uniform `{ok, data|error}` envelope.

## Quick start

No installation or dependencies required — clone and run:

```bash
python -m ts_forecast demo
python -m ts_forecast forecast --values "10,12,13,15,14,16,18,19,21" --model holt --horizon 4
python -m ts_forecast forecast --csv data.csv --model holt_winters --season 12 --format markdown
python -m ts_forecast compare --values "10,12,13,15,14,16,18,19,21,22,24,25,27,28" --horizon 3
python -m ts_forecast models
```

CSV input expects a header row with a `value` column (override with
`--value-column`) and an optional `timestamp` column.

## Python API

```python
from ts_forecast import TimeSeries, ForecastConfig, ForecastingPipeline

series = TimeSeries("monthly_demand", [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 3)
result = ForecastingPipeline(ForecastConfig(horizon=12), auto_select=True).run(series)
print(result["chosen_model"])
print(result["forecast"]["values"])
print(result["report_markdown"])
```

API-like interface (mirrors REST routes, returns JSON-serializable dicts):

```python
from ts_forecast import api
response = api.dispatch("POST /forecast", {
    "values": [10, 12, 13, 15, 14, 16, 18],
    "config": {"model": "holt", "horizon": 4},
})
assert response["ok"]
print(response["data"]["values"])
```

## Project layout

```
ts_forecast/
  errors.py         typed exception hierarchy
  models.py         TimeSeries / Point / Forecast dataclasses
  config.py         validated ForecastConfig
  validation.py     input validation + data-quality report
  statistics.py     descriptive stats, correlation, ACF, regression
  preprocessing.py  imputation, smoothing, transforms, scaling
  decomposition.py  classical decomposition + seasonal strength
  forecasting.py    10 base models + dispatch
  ensemble.py       forecast combination
  intervals.py      normal / quantile / conformal intervals
  metrics.py        accuracy + interval metrics
  backtesting.py    rolling origin, holdout, model comparison
  anomaly.py        z-score / IQR / MAD / jump / residual detection
  features.py       lag / rolling / expanding / calendar features
  synthetic.py      deterministic synthetic series generators
  persistence.py    JSON + CSV save/load
  reporting.py      text / Markdown / HTML reports, ASCII chart
  pipeline.py       end-to-end orchestrator with auto model selection
  api.py            API-like route dispatch with uniform envelope
  cli.py            command-line interface
tests/              unittest suite (50+ tests)
docs/               architecture, user guide, API reference, methods
examples/           runnable example script + sample CSV
```

## Running tests

```bash
python -m unittest discover -s tests -v
```

## Design notes

- **Stdlib only**: no numpy/pandas — every algorithm is implemented from
  first principles, which makes the platform trivially portable and auditable.
- **Validation first**: every public entry point validates lengths,
  finiteness, horizons, smoothing parameters, and season lengths, raising
  typed errors (`ValidationError`, `InsufficientDataError`, `ModelError`).
- **Honest evaluation**: model selection uses rolling-origin backtests, not
  in-sample fit, and intervals are derived from residuals.

## License

MIT — see [LICENSE](LICENSE).


## 📸 Project Snapshot

![Time Series Forecasting project cover](https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=160&section=header&text=Time%20Series%20Forecasting&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Time Series Forecasting repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=time-series-forecasting-platform&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
