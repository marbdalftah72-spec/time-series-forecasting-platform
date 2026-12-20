# User Guide

## CLI commands

| Command | Purpose |
|---|---|
| `demo` | Synthetic seasonal series, auto-selected model, full report |
| `forecast` | Forecast `--values` or `--csv`; `--format text/markdown/html/json`; `--auto-select` |
| `compare` | Backtest every model and rank by RMSE |
| `backtest` | Rolling-origin backtest for one model |
| `describe` | Summary statistics, quality report, ACF |
| `anomalies` | IQR anomaly scan |
| `decompose` | Trend / seasonal / residual decomposition |
| `models` | List model names |

Common flags: `--model`, `--horizon`, `--season`, `--alpha`, `--beta`,
`--gamma`, `--window`, `--ar-order`, `--name`, `--output result.json`.

## Choosing a model

- No pattern / very short series: `naive`, `mean`, or `drift`.
- Trend, no seasonality: `holt` or `linear_trend`.
- Trend + seasonality (≥2 full seasons): `holt_winters` or `seasonal_naive`.
- Autocorrelated stationary data: `ar` with `--ar-order 1..5`.
- Unsure: `--auto-select` (backtests all models and picks the best RMSE),
  or `ensemble` to average several models.

## Input formats

- `--values "10,12,13,15"` (commas, spaces, or semicolons).
- `--csv file.csv` with a `value` column and optional `timestamp` column;
  rename the value column with `--value-column`.

## Reading intervals

Forecasts include lower/upper bounds (95% by default) derived from residual
dispersion and widening with horizon. Wide intervals mean the model fit the
history poorly — check `compare` output and the anomaly scan before trusting
the point forecast.
