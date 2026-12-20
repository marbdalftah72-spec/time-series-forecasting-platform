"""Command-line interface.

Examples:
    python -m ts_forecast demo
    python -m ts_forecast forecast --values "10,12,13,15,14,16,18" --model holt --horizon 4
    python -m ts_forecast forecast --csv data.csv --model holt_winters --season 12 --format markdown
    python -m ts_forecast compare --values "..." --horizon 6
    python -m ts_forecast backtest --values "..." --model ses
    python -m ts_forecast anomalies --values "..."
    python -m ts_forecast describe --values "..."
"""
from __future__ import annotations
import argparse, json, sys
from .config import ForecastConfig, KNOWN_MODELS
from .models import TimeSeries
from .persistence import load_series_csv, parse_values_text, save_json
from .pipeline import ForecastingPipeline
from .reporting import text_report, markdown_report, html_report, ascii_chart
from .synthetic import seasonal_series
from . import api

def _series_from_args(args):
    if getattr(args,"csv",None):
        return load_series_csv(args.csv,name=args.name or "series",value_column=args.value_column)
    if getattr(args,"values",None):
        return TimeSeries(args.name or "series",parse_values_text(args.values))
    raise SystemExit("provide --values or --csv")
def _config_from_args(args):
    return ForecastConfig(model=args.model,horizon=args.horizon,season_length=args.season,
                          alpha=args.alpha,beta=args.beta,gamma=args.gamma,window=args.window,ar_order=args.ar_order)
def _add_common(p):
    p.add_argument("--values",help="comma/space separated numbers")
    p.add_argument("--csv",help="CSV file path")
    p.add_argument("--value-column",default="value")
    p.add_argument("--name",default="series")
    p.add_argument("--model",default="holt",choices=list(KNOWN_MODELS))
    p.add_argument("--horizon",type=int,default=12)
    p.add_argument("--season",type=int,default=12)
    p.add_argument("--alpha",type=float,default=0.3)
    p.add_argument("--beta",type=float,default=0.1)
    p.add_argument("--gamma",type=float,default=0.1)
    p.add_argument("--window",type=int,default=3)
    p.add_argument("--ar-order",type=int,default=2)
    p.add_argument("--output",help="write JSON result to this path")

def build_parser():
    parser=argparse.ArgumentParser(prog="ts-forecast",description="Time Series Forecasting Platform")
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("forecast",help="forecast a series"); _add_common(p)
    p.add_argument("--format",choices=["text","markdown","html","json"],default="text")
    p.add_argument("--auto-select",action="store_true",help="pick best model by backtest")
    for name in ("compare","backtest","anomalies","describe","decompose"):
        p=sub.add_parser(name); _add_common(p)
    p=sub.add_parser("demo",help="run a synthetic seasonal demo")
    p.add_argument("--horizon",type=int,default=12); p.add_argument("--output")
    sub.add_parser("models",help="list available models")
    return parser

def main(argv=None):
    args=build_parser().parse_args(argv)
    try:
        if args.command=="models":
            print("\n".join(KNOWN_MODELS)); return 0
        if args.command=="demo":
            series=seasonal_series()
            result=ForecastingPipeline(ForecastConfig(model="holt_winters",horizon=args.horizon),auto_select=True).run(series)
            print(ascii_chart(series.values,title="Synthetic seasonal series"))
            print(result["report_text"])
            if args.output: save_json(result,args.output); print(f"Wrote {args.output}")
            return 0
        series=_series_from_args(args); cfg=_config_from_args(args)
        if args.command=="forecast":
            result=ForecastingPipeline(cfg,auto_select=args.auto_select).run(series)
            if args.format=="json": print(json.dumps(result["forecast"],indent=2))
            elif args.format=="markdown": print(result["report_markdown"])
            elif args.format=="html":
                from .models import Forecast
                print(html_report(series,Forecast(**result["forecast"])))
            else: print(result["report_text"])
            if args.output: save_json(result,args.output)
            return 0
        payload={"values":series.values,"config":cfg.to_dict(),"horizon":cfg.horizon,"season_length":cfg.season_length}
        route={"compare":"POST /compare","backtest":"POST /backtest","anomalies":"POST /anomalies",
               "describe":"POST /describe","decompose":"POST /decompose"}[args.command]
        response=api.dispatch(route,payload)
        print(json.dumps(response,indent=2,default=str))
        if args.output: save_json(response,args.output)
        return 0 if response["ok"] else 1
    except Exception as exc:
        print(f"error: {exc}",file=sys.stderr); return 1

if __name__=="__main__":
    raise SystemExit(main())
