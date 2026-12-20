"""Prediction intervals from residual dispersion."""
from __future__ import annotations
import math
from .statistics import stdev, quantile
# Normal quantiles for common levels; linear fallback via approximation.
_Z={0.80:1.2816,0.90:1.6449,0.95:1.9600,0.99:2.5758}
def z_for(confidence):
    if confidence in _Z: return _Z[confidence]
    # Acklam-style rough approximation is overkill; nearest tabulated / scaled.
    nearest=min(_Z, key=lambda k: abs(k-confidence))
    return _Z[nearest]
def normal_intervals(values,residuals,confidence=0.95,growth=0.05):
    sigma=stdev(residuals) if len(residuals)>1 else (abs(residuals[0]) if residuals else 0.0)
    z=z_for(confidence); lower=[];upper=[]
    for h,v in enumerate(values,1):
        width=z*sigma*math.sqrt(1+growth*(h-1))
        lower.append(v-width); upper.append(v+width)
    return lower,upper
def quantile_intervals(values,residuals,confidence=0.95):
    if not residuals: return list(values),list(values)
    tail=(1-confidence)/2
    lo,hi=quantile(residuals,tail),quantile(residuals,1-tail)
    return [v+lo for v in values],[v+hi for v in values]
def conformal_intervals(values,calibration_residuals,confidence=0.95):
    if not calibration_residuals: return list(values),list(values)
    q=quantile([abs(r) for r in calibration_residuals],confidence)
    return [v-q for v in values],[v+q for v in values]
