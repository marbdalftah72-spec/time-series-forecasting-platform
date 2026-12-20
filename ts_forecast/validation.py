"""Input validation and data-quality checks."""
from __future__ import annotations
import math
from .errors import ValidationError, InsufficientDataError
from .statistics import describe

def validate_values(values, min_length=2, allow_negative=True, allow_zero=True):
    if values is None: raise ValidationError("values must not be None")
    vals=list(values)
    if len(vals) < min_length: raise InsufficientDataError(f"need at least {min_length} values, got {len(vals)}")
    for i,v in enumerate(vals):
        if isinstance(v,bool) or not isinstance(v,(int,float)): raise ValidationError(f"value at {i} is not numeric: {v!r}")
        if math.isnan(float(v)) or math.isinf(float(v)): raise ValidationError(f"value at {i} is not finite")
        if not allow_negative and v<0: raise ValidationError(f"value at {i} is negative")
        if not allow_zero and v==0: raise ValidationError(f"value at {i} is zero")
    return [float(v) for v in vals]

def validate_horizon(horizon, max_horizon=10000):
    if isinstance(horizon,bool) or not isinstance(horizon,int): raise ValidationError("horizon must be an integer")
    if horizon<=0 or horizon>max_horizon: raise ValidationError(f"horizon must be in 1..{max_horizon}")
    return horizon

def validate_season_length(s, n=None):
    if not isinstance(s,int) or s<1: raise ValidationError("season_length must be a positive integer")
    if n is not None and s>=n: raise ValidationError("season_length must be smaller than series length")
    return s

def validate_alpha(name, value):
    if not (0 < float(value) <= 1): raise ValidationError(f"{name} must be in (0,1]")
    return float(value)

def data_quality_report(values):
    vals=[float(v) for v in values]
    issues=[]
    if len(vals)<3: issues.append("very_short_series")
    if len(set(vals))==1 and vals: issues.append("constant_series")
    zeros=sum(1 for v in vals if v==0)
    if zeros: issues.append(f"contains_{zeros}_zeros")
    negatives=sum(1 for v in vals if v<0)
    if negatives: issues.append(f"contains_{negatives}_negatives")
    jumps=[abs(vals[i]-vals[i-1]) for i in range(1,len(vals))]
    if jumps and max(jumps)>0 and describe(vals)["stdev"]>0 and max(jumps)>5*describe(vals)["stdev"]:
        issues.append("possible_outlier_jump")
    return {"length":len(vals),"zeros":zeros,"negatives":negatives,
            "constant":len(set(vals))==1 if vals else False,"issues":issues,
            "is_usable":len(vals)>=2}
