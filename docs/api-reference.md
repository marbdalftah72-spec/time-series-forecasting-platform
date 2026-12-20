# API Reference

All API functions return `{"ok": True, "data": ...}` or
`{"ok": False, "error": {"type": ..., "message": ...}}`.

## Routes (`ts_forecast.api.dispatch(route, payload)`)

| Route | Payload | Returns |
|---|---|---|
| `GET /health` | — | status + version |
| `GET /models` | — | model name list |
| `POST /describe` | `{values}` | summary, quality, ACF |
| `POST /forecast` | `{values, config}` | forecast dict |
| `POST /backtest` | `{values, config, min_train?, step?}` | folds + aggregate metrics |
| `POST /compare` | `{values, horizon?, season_length?, models?}` | ranking + per-model metrics |
| `POST /holdout` | `{values, config, test_size?}` | holdout metrics |
| `POST /anomalies` | `{values, method?}` | anomaly list |
| `POST /decompose` | `{values, season_length?, model?}` | trend/seasonal/residual |
| `POST /pipeline` | `{values, name?, config, auto_select?}` | full pipeline result |

## Config object

```json
{"model": "holt_winters", "horizon": 12, "season_length": 12,
 "alpha": 0.3, "beta": 0.1, "gamma": 0.1, "window": 3,
 "ar_order": 2, "confidence": 0.95}
```

Unknown keys are ignored; invalid values raise a validation error surfaced
in the envelope.

## Forecast object

`{model, horizon, values[], lower[], upper[], fitted[], residuals[], params{}}`
