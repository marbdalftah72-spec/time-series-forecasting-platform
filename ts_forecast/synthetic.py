"""Deterministic synthetic series generators for demos and tests."""
from __future__ import annotations
import math, random
from .models import TimeSeries

def trend_series(n=48, start=100.0, slope=1.5, noise=0.0, seed=42, name="trend"):
    rng=random.Random(seed)
    return TimeSeries(name,[start+slope*i+rng.gauss(0,noise) for i in range(n)])
def seasonal_series(n=72, base=100.0, slope=0.5, amplitude=15.0, season_length=12, noise=0.0, seed=42, name="seasonal"):
    rng=random.Random(seed)
    vals=[base+slope*i+amplitude*math.sin(2*math.pi*i/season_length)+rng.gauss(0,noise) for i in range(n)]
    return TimeSeries(name,vals,frequency="monthly")
def random_walk(n=100, start=100.0, step_sd=1.0, drift=0.0, seed=42, name="random_walk"):
    rng=random.Random(seed); vals=[start]
    for _ in range(n-1): vals.append(vals[-1]+drift+rng.gauss(0,step_sd))
    return TimeSeries(name,vals)
def ar_series(n=100, phi=0.7, mean_level=50.0, noise=1.0, seed=42, name="ar"):
    rng=random.Random(seed); vals=[mean_level]
    for _ in range(n-1): vals.append(mean_level+phi*(vals[-1]-mean_level)+rng.gauss(0,noise))
    return TimeSeries(name,vals)
def constant_series(n=24, value=10.0, name="constant"): return TimeSeries(name,[value]*n)
def with_anomalies(series, positions=(10,25), magnitude=60.0):
    vals=list(series.values)
    for p in positions:
        if 0<=p<len(vals): vals[p]+=magnitude
    return TimeSeries(series.name+"_anomalous",vals,series.timestamps,series.frequency,series.unit,dict(series.metadata))
