"""Persistence: JSON and CSV for series, forecasts, and results."""
from __future__ import annotations
import csv, json, os
from .models import TimeSeries, Forecast
from .errors import PersistenceError, ValidationError

def save_json(obj, path):
    data=obj.to_dict() if hasattr(obj,"to_dict") else obj
    try:
        parent=os.path.dirname(os.path.abspath(path)); os.makedirs(parent,exist_ok=True)
        with open(path,"w",encoding="utf-8") as fh: json.dump(data,fh,indent=2,sort_keys=True)
    except OSError as exc: raise PersistenceError(str(exc)) from exc
    return path
def load_json(path):
    try:
        with open(path,encoding="utf-8") as fh: return json.load(fh)
    except (OSError,json.JSONDecodeError) as exc: raise PersistenceError(str(exc)) from exc
def save_series(series,path): return save_json(series,path)
def load_series(path): return TimeSeries.from_dict(load_json(path))
def save_forecast(forecast,path): return save_json(forecast,path)
def load_forecast(path):
    d=load_json(path); return Forecast(**d)
def save_series_csv(series,path,value_column="value",timestamp_column="timestamp"):
    try:
        parent=os.path.dirname(os.path.abspath(path)); os.makedirs(parent,exist_ok=True)
        with open(path,"w",newline="",encoding="utf-8") as fh:
            w=csv.writer(fh); w.writerow([timestamp_column,value_column])
            for ts,v in zip(series.timestamps,series.values): w.writerow([ts or "",v])
    except OSError as exc: raise PersistenceError(str(exc)) from exc
    return path
def load_series_csv(path,name="series",value_column="value",timestamp_column="timestamp"):
    try:
        with open(path,newline="",encoding="utf-8") as fh:
            rows=list(csv.DictReader(fh))
    except OSError as exc: raise PersistenceError(str(exc)) from exc
    if not rows: raise ValidationError("CSV has no data rows")
    if value_column not in rows[0]: raise ValidationError(f"missing column {value_column!r}; found {list(rows[0])}")
    values=[]; timestamps=[]
    for i,row in enumerate(rows):
        try: values.append(float(row[value_column]))
        except (TypeError,ValueError): raise ValidationError(f"non-numeric value at row {i+2}")
        timestamps.append(row.get(timestamp_column) or None)
    return TimeSeries(name,values,timestamps)
def parse_values_text(text):
    parts=text.replace(","," ").replace(";"," ").split()
    try: return [float(p) for p in parts]
    except ValueError as exc: raise ValidationError(f"could not parse values: {exc}") from exc
