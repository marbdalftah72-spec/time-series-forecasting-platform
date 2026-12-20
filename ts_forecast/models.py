"""Core data models: series, points, forecasts, intervals."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence, Dict, Any
import math
from .errors import ValidationError

@dataclass(frozen=True)
class Point:
    index: int
    value: float
    timestamp: Optional[str] = None
    def to_dict(self): return asdict(self)

@dataclass
class TimeSeries:
    name: str
    values: List[float]
    timestamps: List[Optional[str]] = field(default_factory=list)
    frequency: str = "unknown"
    unit: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    def __post_init__(self):
        self.values = [float(v) for v in self.values]
        if not self.timestamps:
            self.timestamps = [None] * len(self.values)
        if len(self.timestamps) != len(self.values):
            raise ValidationError("timestamps length must match values length")
        if not self.name:
            raise ValidationError("series name must not be empty")
    def __len__(self): return len(self.values)
    def __iter__(self): return iter(self.values)
    @property
    def points(self): return [Point(i, v, self.timestamps[i]) for i, v in enumerate(self.values)]
    def head(self, n=5): return self.values[:n]
    def tail(self, n=5): return self.values[-n:] if n else []
    def slice(self, start=0, end=None):
        end = len(self.values) if end is None else end
        return TimeSeries(self.name, self.values[start:end], self.timestamps[start:end], self.frequency, self.unit, dict(self.metadata))
    def train_test_split(self, test_size):
        if test_size <= 0 or test_size >= len(self.values):
            raise ValidationError("test_size must be between 1 and len-1")
        return self.slice(0, len(self.values)-test_size), self.slice(len(self.values)-test_size)
    def to_dict(self):
        return {"name": self.name, "values": self.values, "timestamps": self.timestamps,
                "frequency": self.frequency, "unit": self.unit, "metadata": self.metadata}
    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], d["values"], d.get("timestamps") or [], d.get("frequency","unknown"), d.get("unit",""), d.get("metadata") or {})
    def summary(self):
        from .statistics import describe
        return {"name": self.name, "length": len(self), "frequency": self.frequency, **describe(self.values)}

@dataclass
class Forecast:
    model: str
    horizon: int
    values: List[float]
    lower: List[float] = field(default_factory=list)
    upper: List[float] = field(default_factory=list)
    fitted: List[float] = field(default_factory=list)
    residuals: List[float] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    def __post_init__(self):
        if self.horizon != len(self.values):
            raise ValidationError("horizon must equal number of forecast values")
        if self.lower and len(self.lower) != self.horizon: raise ValidationError("lower length mismatch")
        if self.upper and len(self.upper) != self.horizon: raise ValidationError("upper length mismatch")
    def to_dict(self): return asdict(self)
    def intervals(self):
        return list(zip(self.lower, self.values, self.upper)) if self.lower else [(None, v, None) for v in self.values]
