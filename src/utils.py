# src/utils.py
import os
import pandas as pd

def ensure_dirs(paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

def load_weather_csv(path="data/weather.csv", parse_dates=["date"]):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Run data/gen_sample.py or place your CSV there.")
    df = pd.read_csv(path, parse_dates=parse_dates)
    return df
