# make_scalers.py  (place in project root weather-ml/)
import pandas as pd, joblib, os, numpy as np
from sklearn.preprocessing import MinMaxScaler

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
CSV = "weather.csv"

if not os.path.exists(CSV):
    raise SystemExit("Put weather.csv in project root before running make_scalers.py")

df = pd.read_csv(CSV)
df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
df = df.sort_values("date").reset_index(drop=True)
df["temp_lag1"] = df["temp"].shift(1)
df["temp_lag7"] = df["temp"].shift(7)
df["temp_roll7"] = df["temp"].rolling(window=7, min_periods=1).mean()
doy = df["date"].dt.dayofyear.fillna(0).astype(int)
df["sin_doy"] = np.sin(2 * np.pi * doy / 365.0)
df["cos_doy"] = np.cos(2 * np.pi * doy / 365.0)
df = df.ffill().bfill().fillna(0.0)

feature_cols = ["temp","temp_lag1","temp_lag7","temp_roll7","sin_doy","cos_doy","humidity","pressure","wind_speed"]
X = df[feature_cols].values
y = df[["temp"]].values

scaler_X = MinMaxScaler().fit(X)
scaler_y = MinMaxScaler().fit(y)

joblib.dump({"scaler_X": scaler_X, "scaler_y": scaler_y}, os.path.join(MODEL_DIR, "scalers.joblib"))
joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.joblib"))

print("Saved models/scalers.joblib and models/feature_cols.joblib")
