"""Anomaly detection: z-score, IQR fences, residual and jump methods."""
from __future__ import annotations
from .statistics import mean, stdev, quantile, median
from .errors import ValidationError

def zscore_anomalies(values, threshold=3.0):
    mu,sd=mean(values),stdev(values)
    if sd==0: return []
    return [{"index":i,"value":v,"score":abs((v-mu)/sd),"method":"zscore"} for i,v in enumerate(values) if abs((v-mu)/sd)>threshold]
def iqr_anomalies(values, k=1.5):
    q1,q3=quantile(values,0.25),quantile(values,0.75); spread=q3-q1
    lo,hi=q1-k*spread,q3+k*spread
    return [{"index":i,"value":v,"score":max(lo-v,v-hi,0),"method":"iqr","lower":lo,"upper":hi}
            for i,v in enumerate(values) if v<lo or v>hi]
def mad_anomalies(values, threshold=3.5):
    med=median(values); mad=median([abs(v-med) for v in values])
    if mad==0: return []
    out=[]
    for i,v in enumerate(values):
        score=0.6745*abs(v-med)/mad
        if score>threshold: out.append({"index":i,"value":v,"score":score,"method":"mad"})
    return out
def jump_anomalies(values, threshold=None):
    diffs=[abs(values[i]-values[i-1]) for i in range(1,len(values))]
    if not diffs: return []
    limit=threshold if threshold is not None else mean(diffs)+3*(stdev(diffs) if len(diffs)>1 else 0)
    return [{"index":i,"value":values[i],"score":diffs[i-1],"method":"jump"} for i in range(1,len(values)) if diffs[i-1]>limit]
def residual_anomalies(actual, fitted, threshold=3.0):
    if len(actual)!=len(fitted): raise ValidationError("length mismatch")
    residuals=[a-f for a,f in zip(actual,fitted)]
    found=zscore_anomalies(residuals,threshold)
    return [{"index":f["index"],"value":actual[f["index"]],"residual":residuals[f["index"]],"score":f["score"],"method":"residual"} for f in found]
def detect_anomalies(values, method="iqr", **kwargs):
    fn={"zscore":zscore_anomalies,"iqr":iqr_anomalies,"mad":mad_anomalies,"jump":jump_anomalies}.get(method)
    if fn is None: raise ValidationError(f"unknown anomaly method {method!r}")
    return fn(values,**kwargs)
