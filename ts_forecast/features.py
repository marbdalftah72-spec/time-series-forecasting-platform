"""Feature engineering for supervised framing of a series."""
from __future__ import annotations
import math
from .statistics import mean, stdev
from .errors import ValidationError

def lag_features(values, lags=(1,2,3)):
    max_lag=max(lags)
    rows=[]
    for i in range(max_lag,len(values)):
        row={f"lag_{k}":values[i-k] for k in lags}; row["target"]=values[i]; row["index"]=i; rows.append(row)
    return rows
def rolling_features(values, windows=(3,7)):
    rows=[]
    for i in range(len(values)):
        row={"index":i,"value":values[i]}
        for w in windows:
            seg=values[max(0,i-w+1):i+1]
            row[f"rolling_mean_{w}"]=mean(seg)
            row[f"rolling_std_{w}"]=stdev(seg) if len(seg)>1 else 0.0
            row[f"rolling_min_{w}"]=min(seg); row[f"rolling_max_{w}"]=max(seg)
        rows.append(row)
    return rows
def calendar_features(n, season_length=12):
    if season_length<1: raise ValidationError("season_length must be >=1")
    return [{"index":i,"season_position":i%season_length,
             "sin":math.sin(2*math.pi*(i%season_length)/season_length),
             "cos":math.cos(2*math.pi*(i%season_length)/season_length),
             "trend":i} for i in range(n)]
def expanding_features(values):
    rows=[]; total=0.0
    for i,v in enumerate(values):
        total+=v; rows.append({"index":i,"expanding_mean":total/(i+1),"expanding_sum":total,"expanding_max":max(values[:i+1])})
    return rows
def build_feature_table(values, lags=(1,2,3), windows=(3,7), season_length=12):
    lag_rows={r["index"]:r for r in lag_features(values,lags)}
    roll=rolling_features(values,windows); cal=calendar_features(len(values),season_length)
    table=[]
    for i in sorted(lag_rows):
        row={**cal[i],**roll[i],**lag_rows[i]}; table.append(row)
    return table
