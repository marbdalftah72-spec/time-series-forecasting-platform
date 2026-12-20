"""API-like interface: dict-in / dict-out functions mirroring a REST service.

Every function returns a JSON-serializable dict with ``ok`` and either
``data`` or ``error`` — the same envelope a HTTP layer would emit, so the
core can be mounted behind any web framework without changes.
"""
from __future__ import annotations
from .config import ForecastConfig, KNOWN_MODELS
from .forecasting import forecast
from .backtesting import backtest, compare_models, holdout_evaluation
from .anomaly import detect_anomalies
from .decomposition import decompose
from .models import TimeSeries
from .pipeline import ForecastingPipeline
from .statistics import describe, acf
from .validation import data_quality_report
from .errors import ForecastError

def _ok(data): return {"ok":True,"data":data}
def _err(exc): return {"ok":False,"error":{"type":type(exc).__name__,"message":str(exc)}}
def _guard(fn):
    try: return _ok(fn())
    except (ForecastError,ValueError,KeyError,TypeError) as exc: return _err(exc)

def list_models(): return _ok({"models":list(KNOWN_MODELS)})
def health(): return _ok({"status":"healthy","service":"time-series-forecasting-platform","version":"1.0.0"})
def describe_series(payload):
    return _guard(lambda: {"summary":describe(payload["values"]),"quality":data_quality_report(payload["values"]),
                           "acf":acf(payload["values"],min(12,len(payload["values"])-1))})
def create_forecast(payload):
    def run():
        cfg=ForecastConfig.from_dict(payload.get("config") or {})
        return forecast(payload["values"],cfg).to_dict()
    return _guard(run)
def run_backtest(payload):
    def run():
        cfg=ForecastConfig.from_dict(payload.get("config") or {})
        return backtest(payload["values"],cfg,payload.get("min_train"),payload.get("step"))
    return _guard(run)
def compare(payload):
    return _guard(lambda: compare_models(payload["values"],payload.get("horizon",6),payload.get("season_length",12),payload.get("models")))
def holdout(payload):
    def run():
        cfg=ForecastConfig.from_dict(payload.get("config") or {})
        return holdout_evaluation(payload["values"],cfg,payload.get("test_size"))
    return _guard(run)
def anomalies(payload):
    return _guard(lambda: {"anomalies":detect_anomalies(payload["values"],payload.get("method","iqr"))})
def decomposition(payload):
    return _guard(lambda: decompose(payload["values"],payload.get("season_length",12),payload.get("model","additive")))
def run_pipeline(payload):
    def run():
        cfg=ForecastConfig.from_dict(payload.get("config") or {})
        series=TimeSeries(payload.get("name","series"),payload["values"],frequency=payload.get("frequency","unknown"))
        return ForecastingPipeline(cfg,auto_select=bool(payload.get("auto_select"))).run(series)
    return _guard(run)

ROUTES={"GET /health":health,"GET /models":list_models,"POST /describe":describe_series,
        "POST /forecast":create_forecast,"POST /backtest":run_backtest,"POST /compare":compare,
        "POST /holdout":holdout,"POST /anomalies":anomalies,"POST /decompose":decomposition,
        "POST /pipeline":run_pipeline}
def dispatch(route,payload=None):
    fn=ROUTES.get(route)
    if fn is None: return {"ok":False,"error":{"type":"NotFound","message":f"unknown route {route!r}","routes":sorted(ROUTES)}}
    return fn() if payload is None else fn(payload)
