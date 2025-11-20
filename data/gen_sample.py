# data/gen_sample.py
from datetime import datetime
import pandas as pd
import numpy as np
import os

def generate_days(start="2020-01-01", days=800, out_path="data/weather.csv"):
    rng = pd.date_range(start=start, periods=days, freq='D')
    # seasonal temperature (°C) + noise
    base = 20 + 10 * np.sin(2 * np.pi * (rng.dayofyear / 365.25))
    noise = np.random.normal(0, 2, size=len(rng))
    temp = base + noise
    humidity = 60 + 10 * np.cos(2*np.pi*(rng.dayofyear/365.25)) + np.random.normal(0,5,len(rng))
    pressure = 1010 + np.random.normal(0,5,len(rng))
    wind_speed = np.abs(np.random.normal(3,1,len(rng)))

    df = pd.DataFrame({
        'date': rng,
        'temp': np.round(temp, 2),
        'humidity': np.round(humidity, 1),
        'pressure': np.round(pressure, 1),
        'wind_speed': np.round(wind_speed, 2)
    })
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Generated {out_path} ({len(df)} rows)")

if __name__ == "__main__":
    generate_days()
