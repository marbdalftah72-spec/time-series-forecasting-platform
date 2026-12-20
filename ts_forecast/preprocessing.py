"""Preprocessing: imputation, smoothing, transforms, differencing."""
from __future__ import annotations
import math
from .errors import ValidationError
from .statistics import mean, median, quantile

def fill_missing(values, method="linear"):
    vals=list(values)
    known=[i for i,v in enumerate(vals) if v is not None]
    if not known: raise ValidationError("all values are missing")
    fill = mean([vals[i] for i in known]) if method=="mean" else median([vals[i] for i in known]) if method=="median" else None
    out=[]
    for i,v in enumerate(vals):
        if v is not None: out.append(float(v)); continue
        if fill is not None: out.append(fill); continue
        if method=="forward": out.append(float(vals[max(k for k in known if k<i)]) if any(k<i for k in known) else float(vals[known[0]]))
        elif method=="linear":
            prev=[k for k in known if k<i]; nxt=[k for k in known if k>i]
            if prev and nxt:
                p,n=prev[-1],nxt[0]; out.append(vals[p]+(vals[n]-vals[p])*(i-p)/(n-p))
            elif prev: out.append(float(vals[prev[-1]]))
            else: out.append(float(vals[nxt[0]]))
        else: raise ValidationError(f"unknown fill method {method!r}")
    return out

def moving_average(values, window=3):
    if window<1: raise ValidationError("window must be >=1")
    return [mean(values[max(0,i-window+1):i+1]) for i in range(len(values))]
def centered_moving_average(values, window=3):
    if window<1 or window%2==0: raise ValidationError("window must be a positive odd integer")
    h=window//2
    return [mean(values[max(0,i-h):min(len(values),i+h+1)]) for i in range(len(values))]
def exponential_smoothing(values, alpha=0.3):
    if not values: return []
    out=[float(values[0])]
    for v in values[1:]: out.append(alpha*v+(1-alpha)*out[-1])
    return out
def difference(values, lag=1):
    if lag<1 or lag>=len(values): raise ValidationError("lag must be in 1..len-1")
    return [values[i]-values[i-lag] for i in range(lag,len(values))]
def pct_change(values):
    return [0.0 if values[i-1]==0 else (values[i]-values[i-1])/abs(values[i-1]) for i in range(1,len(values))]
def log_transform(values):
    if any(v<=0 for v in values): raise ValidationError("log transform requires positive values")
    return [math.log(v) for v in values]
def exp_transform(values): return [math.exp(v) for v in values]
def sqrt_transform(values):
    if any(v<0 for v in values): raise ValidationError("sqrt requires non-negative values")
    return [math.sqrt(v) for v in values]
def minmax_scale(values):
    lo,hi=min(values),max(values)
    return ([0.0]*len(values),lo,hi) if hi==lo else ([(v-lo)/(hi-lo) for v in values],lo,hi)
def minmax_inverse(scaled, lo, hi): return [v*(hi-lo)+lo for v in scaled]
def standardize(values):
    from .statistics import stdev
    mu,sd=mean(values),stdev(values)
    return ([0.0]*len(values),mu,sd) if sd==0 else ([(v-mu)/sd for v in values],mu,sd)
def winsorize(values, lower_q=0.05, upper_q=0.95):
    lo,hi=quantile(values,lower_q),quantile(values,upper_q)
    return [min(max(v,lo),hi) for v in values]
def clip(values, lo=None, hi=None):
    return [max(lo,v) if lo is not None and v<lo else min(hi,v) if hi is not None and v>hi else v for v in values]
def detrend(values):
    from .statistics import linear_regression
    a,b,_=linear_regression(list(range(len(values))),values)
    return [v-(a+b*i) for i,v in enumerate(values)]
