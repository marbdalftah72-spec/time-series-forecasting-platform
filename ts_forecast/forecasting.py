"""Forecasting models: baselines, exponential smoothing, trend, AR."""
from __future__ import annotations
import math
from .errors import ValidationError, ModelError
from .models import Forecast
from .statistics import mean, linear_regression
from .validation import validate_values, validate_horizon, validate_alpha, validate_season_length
from .intervals import normal_intervals

def _make(name,train,forecast_values,fitted,params,confidence=0.95):
    residuals=[train[i]-fitted[i] for i in range(len(fitted))] if fitted else []
    lower,upper=normal_intervals(forecast_values,residuals,confidence)
    return Forecast(name,len(forecast_values),list(forecast_values),lower,upper,list(fitted),residuals,params)

def naive(values,horizon,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon)
    fitted=[v[0]]+v[:-1]
    return _make("naive",v,[v[-1]]*horizon,fitted,{},confidence)
def seasonal_naive(values,horizon,season_length=12,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon); validate_season_length(season_length,len(v))
    fitted=[v[i-season_length] if i>=season_length else v[i] for i in range(len(v))]
    fc=[v[len(v)-season_length+(h%season_length)] for h in range(horizon)]
    return _make("seasonal_naive",v,fc,fitted,{"season_length":season_length},confidence)
def mean_forecast(values,horizon,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon); mu=mean(v)
    return _make("mean",v,[mu]*horizon,[mu]*len(v),{"mean":mu},confidence)
def drift(values,horizon,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon)
    slope=(v[-1]-v[0])/(len(v)-1)
    fitted=[v[0]+slope*i for i in range(len(v))]
    fc=[v[-1]+slope*h for h in range(1,horizon+1)]
    return _make("drift",v,fc,fitted,{"slope":slope},confidence)
def moving_average_forecast(values,horizon,window=3,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon)
    if window<1 or window>len(v): raise ValidationError("window must be in 1..len")
    fitted=[mean(v[max(0,i-window):i]) if i else v[0] for i in range(len(v))]
    return _make("moving_average",v,[mean(v[-window:])]*horizon,fitted,{"window":window},confidence)
def ses(values,horizon,alpha=0.3,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon); validate_alpha("alpha",alpha)
    level=v[0]; fitted=[level]
    for x in v[1:]:
        fitted.append(level); level=alpha*x+(1-alpha)*level
    return _make("ses",v,[level]*horizon,fitted,{"alpha":alpha,"level":level},confidence)
def holt(values,horizon,alpha=0.3,beta=0.1,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon); validate_alpha("alpha",alpha); validate_alpha("beta",beta)
    level,trend=v[0],(v[1]-v[0] if len(v)>1 else 0.0); fitted=[level]
    for x in v[1:]:
        fitted.append(level+trend)
        prev=level; level=alpha*x+(1-alpha)*(level+trend); trend=beta*(level-prev)+(1-beta)*trend
    fc=[level+trend*h for h in range(1,horizon+1)]
    return _make("holt",v,fc,fitted,{"alpha":alpha,"beta":beta,"level":level,"trend":trend},confidence)
def holt_winters(values,horizon,season_length=12,alpha=0.3,beta=0.1,gamma=0.1,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon); validate_season_length(season_length,len(v))
    for n,a in (("alpha",alpha),("beta",beta),("gamma",gamma)): validate_alpha(n,a)
    if len(v)<2*season_length: raise ModelError("holt_winters needs at least two seasons")
    first,second=mean(v[:season_length]),mean(v[season_length:2*season_length])
    level,trend=first,(second-first)/season_length
    seasonal=[v[i]-first for i in range(season_length)]
    fitted=[]
    for i,x in enumerate(v):
        s=seasonal[i%season_length]; fitted.append(level+trend+s if i else level+s)
        prev=level
        level=alpha*(x-s)+(1-alpha)*(level+trend)
        trend=beta*(level-prev)+(1-beta)*trend
        seasonal[i%season_length]=gamma*(x-level)+(1-gamma)*s
    fc=[level+trend*h+seasonal[(len(v)+h-1)%season_length] for h in range(1,horizon+1)]
    return _make("holt_winters",v,fc,fitted,{"alpha":alpha,"beta":beta,"gamma":gamma,"season_length":season_length,"level":level,"trend":trend},confidence)
def linear_trend(values,horizon,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon)
    a,b,r2=linear_regression(list(range(len(v))),v)
    fitted=[a+b*i for i in range(len(v))]
    fc=[a+b*(len(v)+h) for h in range(horizon)]
    return _make("linear_trend",v,fc,fitted,{"intercept":a,"slope":b,"r2":r2},confidence)

def _solve(A,b):
    n=len(b); M=[row[:]+[b[i]] for i,row in enumerate(A)]
    for c in range(n):
        piv=max(range(c,n),key=lambda r:abs(M[r][c]))
        if abs(M[piv][c])<1e-12: raise ModelError("singular design matrix")
        M[c],M[piv]=M[piv],M[c]
        d=M[c][c]; M[c]=[x/d for x in M[c]]
        for r in range(n):
            if r!=c and M[r][c]:
                f=M[r][c]; M[r]=[x-f*y for x,y in zip(M[r],M[c])]
    return [M[i][n] for i in range(n)]

def ar_forecast(values,horizon,order=2,confidence=0.95):
    v=validate_values(values); validate_horizon(horizon)
    if order<1 or len(v)<=order+2: raise ValidationError("order too large for series")
    # OLS with intercept: y_t = c + phi1 y_{t-1}+...
    X=[[1.0]+[v[t-k] for k in range(1,order+1)] for t in range(order,len(v))]
    y=v[order:]
    p=order+1
    A=[[sum(row[i]*row[j] for row in X)+(1e-8 if i==j else 0) for j in range(p)] for i in range(p)]
    b=[sum(row[i]*yy for row,yy in zip(X,y)) for i in range(p)]
    coef=_solve(A,b)
    fitted=v[:order]+[sum(c*x for c,x in zip(coef,row)) for row in X]
    history=list(v); fc=[]
    for _ in range(horizon):
        nxt=coef[0]+sum(coef[k]*history[-k] for k in range(1,order+1))
        fc.append(nxt); history.append(nxt)
    return _make("ar",v,fc,fitted,{"order":order,"coefficients":coef},confidence)

MODELS={"naive":lambda v,h,c:naive(v,h,c.confidence),
 "seasonal_naive":lambda v,h,c:seasonal_naive(v,h,c.season_length,c.confidence),
 "mean":lambda v,h,c:mean_forecast(v,h,c.confidence),
 "drift":lambda v,h,c:drift(v,h,c.confidence),
 "moving_average":lambda v,h,c:moving_average_forecast(v,h,c.window,c.confidence),
 "ses":lambda v,h,c:ses(v,h,c.alpha,c.confidence),
 "holt":lambda v,h,c:holt(v,h,c.alpha,c.beta,c.confidence),
 "holt_winters":lambda v,h,c:holt_winters(v,h,c.season_length,c.alpha,c.beta,c.gamma,c.confidence),
 "linear_trend":lambda v,h,c:linear_trend(v,h,c.confidence),
 "ar":lambda v,h,c:ar_forecast(v,h,c.ar_order,c.confidence)}
def forecast(values,config):
    from .config import ForecastConfig
    cfg=config if isinstance(config,ForecastConfig) else ForecastConfig.from_dict(config)
    if cfg.model=="ensemble":
        from .ensemble import ensemble_forecast
        return ensemble_forecast(values,cfg)
    return MODELS[cfg.model](values,cfg.horizon,cfg)
