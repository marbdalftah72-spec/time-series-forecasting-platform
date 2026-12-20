# Architecture

## Layers

1. **Core models** (`models.py`, `errors.py`, `config.py`) — immutable-ish
   dataclasses and a validated configuration object. No I/O.
2. **Numerical foundation** (`statistics.py`, `validation.py`) — descriptive
   statistics, correlation/ACF, OLS regression, and all input guards.
3. **Transforms** (`preprocessing.py`, `decomposition.py`, `features.py`) —
   pure functions from list-of-float to list-of-float or feature tables.
4. **Forecasting** (`forecasting.py`, `ensemble.py`, `intervals.py`) — each
   model takes `(values, horizon, params)` and returns a `Forecast` with
   fitted values, residuals, and prediction intervals.
5. **Evaluation** (`metrics.py`, `backtesting.py`, `anomaly.py`) — accuracy
   metrics, rolling-origin backtests, model comparison, anomaly detection.
6. **Orchestration** (`pipeline.py`) — validate → diagnose → (auto-select via
   backtest) → forecast → holdout metrics → reports, in one result dict.
7. **Interfaces** (`api.py`, `cli.py`, `persistence.py`, `reporting.py`) —
   dict-in/dict-out API envelope, argparse CLI, JSON/CSV storage, and
   text/Markdown/HTML reports.

## Data flow

```
CSV / values ──► TimeSeries ──► validation ──► pipeline
                                                  ├─ quality + summary + ACF
                                                  ├─ anomaly scan (IQR)
                                                  ├─ decomposition (if ≥2 seasons)
                                                  ├─ compare_models (if auto_select)
                                                  ├─ forecast + intervals
                                                  └─ holdout metrics + reports
```

## Key decisions

- **Stdlib only** for portability and auditability; AR(p) is solved with
  Gaussian elimination on the normal equations with a tiny ridge term.
- **Uniform API envelope** `{ok, data}` / `{ok, error:{type,message}}` so a
  future HTTP layer is a thin adapter over `api.dispatch`.
- **Typed errors** distinguish bad input (`ValidationError`), too little
  data (`InsufficientDataError`), model failures (`ModelError`), and I/O
  failures (`PersistenceError`).
- **Backtest-driven selection** avoids choosing models by in-sample fit.
