"""Classical additive/multiplicative decomposition."""
from __future__ import annotations
from .errors import ValidationError
from .preprocessing import centered_moving_average
from .statistics import mean

def seasonal_indices(values, season_length):
    if season_length<2: raise ValidationError("season_length must be >=2")
    if len(values)<2*season_length: raise ValidationError("need at least two full seasons")
    trend=centered_moving_average(values, season_length if season_length%2 else season_length+1)
    buckets=[[] for _ in range(season_length)]
    for i,(v,t) in enumerate(zip(values,trend)): buckets[i%season_length].append(v-t)
    idx=[mean(b) if b else 0.0 for b in buckets]
    adj=mean(idx)
    return [x-adj for x in idx]

def decompose(values, season_length=12, model="additive"):
    if model not in ("additive","multiplicative"): raise ValidationError("model must be additive or multiplicative")
    if model=="multiplicative" and any(v<=0 for v in values): raise ValidationError("multiplicative needs positive values")
    trend=centered_moving_average(values, season_length if season_length%2 else season_length+1)
    if model=="additive":
        idx=seasonal_indices(values,season_length)
        seasonal=[idx[i%season_length] for i in range(len(values))]
        residual=[v-t-s for v,t,s in zip(values,trend,seasonal)]
    else:
        buckets=[[] for _ in range(season_length)]
        for i,(v,t) in enumerate(zip(values,trend)):
            if t!=0: buckets[i%season_length].append(v/t)
        idx=[mean(b) if b else 1.0 for b in buckets]; adj=mean(idx); idx=[x/adj for x in idx]
        seasonal=[idx[i%season_length] for i in range(len(values))]
        residual=[v/(t*s) if t*s!=0 else 0.0 for v,t,s in zip(values,trend,seasonal)]
    return {"trend":trend,"seasonal":seasonal,"residual":residual,"seasonal_indices":idx,"model":model,"season_length":season_length}

def deseasonalize(values, season_length=12):
    idx=seasonal_indices(values,season_length)
    return [v-idx[i%season_length] for i,v in enumerate(values)]
def seasonal_strength(values, season_length=12):
    d=decompose(values,season_length)
    from .statistics import variance
    denom=variance([s+r for s,r in zip(d["seasonal"],d["residual"])])
    return 0.0 if denom==0 else max(0.0,1-variance(d["residual"])/denom)
