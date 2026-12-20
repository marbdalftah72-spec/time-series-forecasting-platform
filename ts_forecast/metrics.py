"""Forecast accuracy metrics."""
from __future__ import annotations
import math
from .errors import ValidationError
from .statistics import mean

def _pair(a,p):
    if len(a)!=len(p): raise ValidationError("actual/predicted length mismatch")
    if not a: raise ValidationError("empty inputs")
    return list(a),list(p)
def mae(a,p): a,p=_pair(a,p); return mean([abs(x-y) for x,y in zip(a,p)])
def mse(a,p): a,p=_pair(a,p); return mean([(x-y)**2 for x,y in zip(a,p)])
def rmse(a,p): return math.sqrt(mse(a,p))
def mape(a,p):
    a,p=_pair(a,p); terms=[abs((x-y)/x) for x,y in zip(a,p) if x!=0]
    return mean(terms)*100 if terms else float("inf")
def smape(a,p):
    a,p=_pair(a,p)
    return mean([0.0 if abs(x)+abs(y)==0 else 2*abs(x-y)/(abs(x)+abs(y)) for x,y in zip(a,p)])*100
def bias(a,p): a,p=_pair(a,p); return mean([y-x for x,y in zip(a,p)])
def mase(a,p,train,season_length=1):
    if len(train)<=season_length: raise ValidationError("train too short for MASE")
    scale=mae(train[season_length:],train[:-season_length])
    return float("inf") if scale==0 else mae(a,p)/scale
def r_squared(a,p):
    a,p=_pair(a,p); mu=mean(a); tot=sum((x-mu)**2 for x in a)
    return 1.0 if tot==0 else 1-sum((x-y)**2 for x,y in zip(a,p))/tot
def coverage(actual,lower,upper):
    if not (len(actual)==len(lower)==len(upper)) or not actual: raise ValidationError("length mismatch")
    return sum(1 for x,lo,hi in zip(actual,lower,upper) if lo<=x<=hi)/len(actual)
def interval_width(lower,upper):
    if len(lower)!=len(upper) or not lower: raise ValidationError("length mismatch")
    return mean([hi-lo for lo,hi in zip(lower,upper)])
def directional_accuracy(actual,predicted,last_train=None):
    a,p=_pair(actual,predicted)
    prev=last_train if last_train is not None else a[0]
    hits=total=0
    for x,y in zip(a,p):
        if x!=prev:
            total+=1; hits+= (1 if (x-prev)*(y-prev)>0 else 0)
        prev=x
    return hits/total if total else 1.0
def evaluate(actual,predicted,train=None,season_length=1):
    out={"mae":mae(actual,predicted),"rmse":rmse(actual,predicted),"mape":mape(actual,predicted),
         "smape":smape(actual,predicted),"bias":bias(actual,predicted),"r2":r_squared(actual,predicted),
         "directional_accuracy":directional_accuracy(actual,predicted, train[-1] if train else None)}
    if train: out["mase"]=mase(actual,predicted,train,season_length)
    return out
