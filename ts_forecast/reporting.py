"""Human-readable reporting: text, Markdown, and standalone HTML."""
from __future__ import annotations
import html
from .statistics import describe

def _fmt(x): return f"{x:,.4f}" if isinstance(x,float) else str(x)
def forecast_table(forecast):
    rows=[]
    for i,v in enumerate(forecast.values,1):
        lo=forecast.lower[i-1] if forecast.lower else None
        hi=forecast.upper[i-1] if forecast.upper else None
        rows.append({"step":i,"forecast":v,"lower":lo,"upper":hi})
    return rows
def text_report(series,forecast,metrics=None):
    d=describe(series.values)
    lines=[f"Time Series Forecast Report: {series.name}","="*60,
           f"Observations: {len(series)}  Frequency: {series.frequency}",
           f"Mean: {_fmt(d['mean'])}  Median: {_fmt(d['median'])}  Stdev: {_fmt(d['stdev'])}",
           f"Min: {_fmt(d['min'])}  Max: {_fmt(d['max'])}  Last: {_fmt(d['last'])}","",
           f"Model: {forecast.model}  Horizon: {forecast.horizon}","",
           f"{'Step':>6} {'Forecast':>14} {'Lower':>14} {'Upper':>14}"]
    for r in forecast_table(forecast):
        lines.append(f"{r['step']:>6} {r['forecast']:>14.4f} {r['lower'] if r['lower'] is not None else float('nan'):>14.4f} {r['upper'] if r['upper'] is not None else float('nan'):>14.4f}")
    if metrics:
        lines+=["","Metrics:"]+[f"  {k}: {_fmt(v)}" for k,v in metrics.items()]
    return "\n".join(lines)+"\n"
def markdown_report(series,forecast,metrics=None,comparison=None):
    d=describe(series.values)
    lines=[f"# Forecast Report — {series.name}","",
           f"- Observations: **{len(series)}**",f"- Frequency: {series.frequency}",
           f"- Mean: {_fmt(d['mean'])} | Median: {_fmt(d['median'])} | Stdev: {_fmt(d['stdev'])}",
           f"- Model: **{forecast.model}** | Horizon: {forecast.horizon}","",
           "| Step | Forecast | Lower | Upper |","|---:|---:|---:|---:|"]
    for r in forecast_table(forecast):
        lines.append(f"| {r['step']} | {r['forecast']:.4f} | {r['lower']:.4f} | {r['upper']:.4f} |" if r['lower'] is not None else f"| {r['step']} | {r['forecast']:.4f} |  |  |")
    if metrics:
        lines+=["","## Metrics","","| Metric | Value |","|---|---:|"]+[f"| {k} | {_fmt(v)} |" for k,v in metrics.items()]
    if comparison and comparison.get("results"):
        lines+=["","## Model Comparison (backtest)","","| Model | RMSE | MAE | MAPE |","|---|---:|---:|---:|"]
        for r in comparison["results"]:
            if r["aggregate"]: lines.append(f"| {r['model']} | {r['aggregate']['rmse']:.4f} | {r['aggregate']['mae']:.4f} | {r['aggregate']['mape']:.2f} |")
            else: lines.append(f"| {r['model']} | — | — | — |")
    return "\n".join(lines)+"\n"
def html_report(series,forecast,metrics=None):
    md_rows="".join(f"<tr><td>{r['step']}</td><td>{r['forecast']:.4f}</td><td>{r['lower']:.4f}</td><td>{r['upper']:.4f}</td></tr>" if r['lower'] is not None else f"<tr><td>{r['step']}</td><td>{r['forecast']:.4f}</td><td></td><td></td></tr>" for r in forecast_table(forecast))
    metric_html=""
    if metrics:
        metric_html="<h2>Metrics</h2><ul>"+"".join(f"<li>{html.escape(str(k))}: {_fmt(v)}</li>" for k,v in metrics.items())+"</ul>"
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>Forecast — {html.escape(series.name)}</title>"
            "<style>body{font-family:system-ui,sans-serif;margin:2rem}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.4rem .8rem}</style></head><body>"
            f"<h1>Forecast Report — {html.escape(series.name)}</h1>"
            f"<p>Model: <strong>{html.escape(forecast.model)}</strong> · Horizon: {forecast.horizon} · Observations: {len(series)}</p>"
            f"<table><tr><th>Step</th><th>Forecast</th><th>Lower</th><th>Upper</th></tr>{md_rows}</table>{metric_html}</body></html>\n")
def ascii_chart(values,width=60,height=12,title=""):
    if not values: return ""
    lo,hi=min(values),max(values); span=(hi-lo) or 1.0
    # Downsample by averaging into width buckets.
    buckets=[]
    for i in range(width):
        seg=values[int(i*len(values)/width):max(int((i+1)*len(values)/width),int(i*len(values)/width)+1)]
        buckets.append(sum(seg)/len(seg))
    lines=[title] if title else []
    for row in range(height-1,-1,-1):
        threshold=lo+span*row/(height-1)
        lines.append("".join("*" if v>=threshold else " " for v in buckets))
    lines.append(f"min={lo:.2f} max={hi:.2f} n={len(values)}")
    return "\n".join(lines)
