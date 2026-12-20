"""Configuration objects with validation and JSON round-trip."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json
from .errors import ValidationError
from .validation import validate_horizon, validate_alpha

KNOWN_MODELS=("naive","seasonal_naive","mean","drift","moving_average","ses","holt","holt_winters","linear_trend","ar","ensemble")

@dataclass
class ForecastConfig:
    model: str = "holt"
    horizon: int = 12
    season_length: int = 12
    alpha: float = 0.3
    beta: float = 0.1
    gamma: float = 0.1
    window: int = 3
    ar_order: int = 2
    confidence: float = 0.95
    def __post_init__(self): self.validate()
    def validate(self):
        if self.model not in KNOWN_MODELS: raise ValidationError(f"unknown model {self.model!r}; choose from {KNOWN_MODELS}")
        validate_horizon(self.horizon)
        if self.season_length<1: raise ValidationError("season_length must be >=1")
        validate_alpha("alpha",self.alpha); validate_alpha("beta",self.beta); validate_alpha("gamma",self.gamma)
        if self.window<1: raise ValidationError("window must be >=1")
        if self.ar_order<1: raise ValidationError("ar_order must be >=1")
        if not 0<self.confidence<1: raise ValidationError("confidence must be in (0,1)")
        return self
    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls,d): return cls(**{k:v for k,v in d.items() if k in cls.__dataclass_fields__})
    def to_json(self): return json.dumps(self.to_dict(),indent=2,sort_keys=True)
    @classmethod
    def from_json(cls,text): return cls.from_dict(json.loads(text))
