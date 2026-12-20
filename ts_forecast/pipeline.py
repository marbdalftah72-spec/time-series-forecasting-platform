"""End-to-end pipeline: validate -> diagnose -> select -> forecast -> report."""
from __future__ import annotations
from .config import ForecastConfig
from .forecasting import forecast
from .backtesting import compare_models, holdout_evaluation
from .anomaly import detect_anomalies
from .decomposition import decompose, seasonal_strength
from .validation import validate_values, data_quality_report
from .statistics import describe, acf
from .reporting import markdown_report, text_report
from .models import TimeSeries

class ForecastingPipeline:
    def __init__(self, config=None, auto_select=False):
        self.config=config or ForecastConfig()
        self.auto_select=auto_select
        self.result=None
    def run(self, series):
        if not isinstance(series,TimeSeries): series=TimeSeries("series",list(series))
        values=validate_values(series.values,min_length=3)
        comparison=None; chosen=self.config.model
        if self.auto_select:
            comparison=compare_models(values,horizon=min(self.config.horizon,max(1,len(values)//6)),
                                      season_length=self.config.season_length)
            if comparison["best"]: chosen=comparison["best"]
        cfg=ForecastConfig.from_dict({**self.config.to_dict(),"model":chosen})
        fc=forecast(values,cfg)
        holdout=None
        if len(values)>cfg.horizon+5:
            try: holdout=holdout_evaluation(values,cfg)
            except Exception: holdout=None
        decomposition=None; strength=None
        if len(values)>=2*cfg.season_length and cfg.season_length>=2:
            try:
                decomposition=decompose(values,cfg.season_length)
                strength=seasonal_strength(values,cfg.season_length)
            except Exception: pass
        self.result={
            "series":series.to_dict(),"config":cfg.to_dict(),"chosen_model":chosen,
            "forecast":fc.to_dict(),"summary":describe(values),
            "quality":data_quality_report(values),
            "anomalies":detect_anomalies(values,"iqr"),
            "acf":acf(values,min(12,len(values)-1)),
            "holdout":holdout,"comparison":comparison,
            "seasonal_strength":strength,
            "decomposition":decomposition,
            "report_markdown":markdown_report(series,fc,holdout["metrics"] if holdout else None,comparison),
            "report_text":text_report(series,fc,holdout["metrics"] if holdout else None),
        }
        return self.result
    def forecast_only(self, series):
        values=series.values if isinstance(series,TimeSeries) else list(series)
        return forecast(values,self.config)
