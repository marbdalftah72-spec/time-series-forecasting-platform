"""Descriptive statistics and correlation utilities (stdlib only)."""
from __future__ import annotations
import math
from typing import Sequence, List
from .errors import InsufficientDataError, ValidationError

def _check(xs, n=1):
    if len(xs) < n: raise InsufficientDataError(f"need at least {n} values, got {len(xs)}")
def mean(xs): _check(xs); return sum(xs)/len(xs)
def median(xs):
    _check(xs); s=sorted(xs); m=len(s)//2
    return s[m] if len(s)%2 else (s[m-1]+s[m])/2
def variance(xs, sample=False):
    _check(xs, 2 if sample else 1); mu=mean(xs)
    return sum((x-mu)**2 for x in xs)/(len(xs)-(1 if sample else 0))
def stdev(xs, sample=False): return math.sqrt(variance(xs, sample))
def quantile(xs, q):
    _check(xs)
    if not 0 <= q <= 1: raise ValidationError("q must be in [0,1]")
    s=sorted(xs); pos=q*(len(s)-1); lo=int(math.floor(pos)); hi=int(math.ceil(pos))
    return s[lo] if lo==hi else s[lo]+(s[hi]-s[lo])*(pos-lo)
def iqr(xs): return quantile(xs,0.75)-quantile(xs,0.25)
def describe(xs):
    _check(xs)
    return {"count":len(xs),"mean":mean(xs),"median":median(xs),"min":min(xs),"max":max(xs),
            "range":max(xs)-min(xs),"variance":variance(xs),"stdev":stdev(xs),
            "q1":quantile(xs,0.25),"q3":quantile(xs,0.75),"iqr":iqr(xs),
            "sum":sum(xs),"first":xs[0],"last":xs[-1]}
def covariance(xs, ys):
    if len(xs)!=len(ys): raise ValidationError("length mismatch")
    _check(xs); mx,my=mean(xs),mean(ys)
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/len(xs)
def correlation(xs, ys):
    sx,sy=stdev(xs),stdev(ys)
    if sx==0 or sy==0: return 0.0
    return covariance(xs,ys)/(sx*sy)
def autocorrelation(xs, lag=1):
    _check(xs, lag+1)
    if lag<0: raise ValidationError("lag must be >= 0")
    if lag==0: return 1.0
    return correlation(xs[:-lag], xs[lag:])
def acf(xs, max_lag=10):
    return [autocorrelation(xs, k) for k in range(min(max_lag, len(xs)-1)+1)]
def skewness(xs):
    _check(xs); mu=mean(xs); sd=stdev(xs)
    return 0.0 if sd==0 else mean([((x-mu)/sd)**3 for x in xs])
def kurtosis(xs):
    _check(xs); mu=mean(xs); sd=stdev(xs)
    return 0.0 if sd==0 else mean([((x-mu)/sd)**4 for x in xs])-3
def coefficient_of_variation(xs):
    mu=mean(xs); return 0.0 if mu==0 else stdev(xs)/abs(mu)
def zscores(xs):
    mu,sd=mean(xs),stdev(xs)
    return [0.0]*len(xs) if sd==0 else [(x-mu)/sd for x in xs]
def linear_regression(xs, ys):
    """Return (intercept, slope, r_squared)."""
    if len(xs)!=len(ys): raise ValidationError("length mismatch")
    _check(xs,2); mx,my=mean(xs),mean(ys)
    denom=sum((x-mx)**2 for x in xs)
    slope=0.0 if denom==0 else sum((x-mx)*(y-my) for x,y in zip(xs,ys))/denom
    intercept=my-slope*mx
    ss_tot=sum((y-my)**2 for y in ys); ss_res=sum((y-(intercept+slope*x))**2 for x,y in zip(xs,ys))
    r2=1.0 if ss_tot==0 else 1-ss_res/ss_tot
    return intercept, slope, r2
