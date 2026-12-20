"""Ensemble combination of base forecasters."""
from __future__ import annotations
from .models import Forecast
from .statistics import mean, median
from .errors import ValidationError
from .intervals import normal_intervals

DEFAULT_MEMBERS=("naive","drift","ses","holt","linear_trend","moving_average")
def combine(forecasts, method="mean", weights=None):
    if not forecasts: raise ValidationError("no forecasts to combine")
    h=forecasts[0].horizon
    if any(f.horizon!=h for f in forecasts): raise ValidationError("horizon mismatch")
    if weights is not None:
        if len(weights)!=len(forecasts) or sum(weights)<=0: raise ValidationError("invalid weights")
        w=[x/sum(weights) for x in weights]
        values=[sum(wi*f.values[i] for wi,f in zip(w,forecasts)) for i in range(h)]
    elif method=="mean": values=[mean([f.values[i] for f in forecasts]) for i in range(h)]
    elif method=="median": values=[median([f.values[i] for f in forecasts]) for i in range(h)]
    elif method=="trimmed_mean":
        values=[]
        for i in range(h):
            s=sorted(f.values[i] for f in forecasts); values.append(mean(s[1:-1]) if len(s)>2 else mean(s))
    else: raise ValidationError(f"unknown combine method {method!r}")
    fitted=[]
    if forecasts[0].fitted:
        n=min(len(f.fitted) for f in forecasts)
        fitted=[mean([f.fitted[i] for f in forecasts]) for i in range(n)]
    return Forecast("ensemble",h,values,[],[],fitted,[],{"members":[f.model for f in forecasts],"method":method})

def ensemble_forecast(values, config, members=DEFAULT_MEMBERS, method="mean"):
    from .forecasting import MODELS
    from .config import ForecastConfig
    parts=[]
    for m in members:
        cfg=ForecastConfig.from_dict({**config.to_dict(),"model":m})
        try: parts.append(MODELS[m](values,config.horizon,cfg))
        except Exception: continue
    if not parts: raise ValidationError("no ensemble member could be fitted")
    out=combine(parts,method)
    residuals=[values[i]-out.fitted[i] for i in range(len(out.fitted))]
    out.residuals=residuals
    out.lower,out.upper=normal_intervals(out.values,residuals,config.confidence)
    return out
