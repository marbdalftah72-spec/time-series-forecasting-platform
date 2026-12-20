"""Rolling-origin backtesting and model selection."""
from __future__ import annotations
from dataclasses import replace
from .config import ForecastConfig, KNOWN_MODELS
from .forecasting import forecast
from .metrics import evaluate
from .statistics import mean
from .errors import ValidationError

def rolling_origin_splits(n, horizon, min_train, step=1):
    if horizon<1 or min_train<2 or step<1: raise ValidationError("invalid split parameters")
    splits=[]; start=min_train
    while start+horizon<=n:
        splits.append((start,start+horizon)); start+=step
    return splits

def backtest(values, config, min_train=None, step=None):
    cfg=config if isinstance(config,ForecastConfig) else ForecastConfig.from_dict(config)
    n=len(values); horizon=cfg.horizon
    min_train=min_train or max(10, n//2)
    step=step or horizon
    splits=rolling_origin_splits(n,horizon,min_train,step)
    if not splits: raise ValidationError("series too short for backtest with this horizon/min_train")
    folds=[]
    for train_end,test_end in splits:
        train,test=list(values[:train_end]),list(values[train_end:test_end])
        fc=forecast(train,cfg)
        folds.append({"train_end":train_end,"actual":test,"predicted":fc.values,
                      "metrics":evaluate(test,fc.values,train,cfg.season_length)})
    keys=folds[0]["metrics"].keys()
    aggregate={k:mean([f["metrics"][k] for f in folds]) for k in keys}
    return {"model":cfg.model,"horizon":horizon,"folds":folds,"aggregate":aggregate,"n_folds":len(folds)}

def compare_models(values, horizon=6, season_length=12, models=None, min_train=None):
    models=models or [m for m in KNOWN_MODELS if m not in ("ensemble",)]
    results=[]
    for m in models:
        cfg=ForecastConfig(model=m,horizon=horizon,season_length=season_length)
        try:
            bt=backtest(values,cfg,min_train=min_train)
            results.append({"model":m,"aggregate":bt["aggregate"],"n_folds":bt["n_folds"],"error":None})
        except Exception as exc:
            results.append({"model":m,"aggregate":None,"n_folds":0,"error":str(exc)})
    ok=[r for r in results if r["aggregate"]]
    ok.sort(key=lambda r:r["aggregate"]["rmse"])
    return {"ranking":[r["model"] for r in ok],"best":ok[0]["model"] if ok else None,"results":results}

def holdout_evaluation(values, config, test_size=None):
    cfg=config if isinstance(config,ForecastConfig) else ForecastConfig.from_dict(config)
    test_size=test_size or cfg.horizon
    if test_size>=len(values): raise ValidationError("test_size too large")
    train,test=list(values[:-test_size]),list(values[-test_size:])
    cfg2=replace(cfg,horizon=test_size)
    fc=forecast(train,cfg2)
    return {"model":cfg.model,"actual":test,"predicted":fc.values,
            "metrics":evaluate(test,fc.values,train,cfg.season_length)}
