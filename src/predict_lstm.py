# src/predict_lstm.py
import os
import joblib
import numpy as np
import pandas as pd
import torch
from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN, MODEL_DIR, MODEL_WEIGHTS, SCALER_PATH
from src.utils import load_weather_csv, ensure_dirs

ensure_dirs([MODEL_DIR])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def predict_next(path="data/weather.csv"):
    df = load_weather_csv(path)

    # load scaler + features
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Scaler/features not found. Train first.")
    obj = joblib.load(SCALER_PATH)
    scaler = obj["scaler"] if isinstance(obj, dict) and "scaler" in obj else obj
    features = obj.get("features") if isinstance(obj, dict) else None
    if features is None:
        # fallback: univariate
        features = ["temp"]

    # ensure date parsing
    if "date" in df.columns:
        df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')

    # recreate the same feature engineering used in training (lags, roll, season)
    df = df.copy()
    if "temp" not in df.columns:
        raise ValueError("data/weather.csv must contain 'temp' column")

    if "date" in df.columns:
        df['doy'] = df['date'].dt.dayofyear
        df['sin_doy'] = np.sin(2 * np.pi * df['doy'] / 365.25)
        df['cos_doy'] = np.cos(2 * np.pi * df['doy'] / 365.25)
    df['temp_lag1'] = df['temp'].shift(1)
    df['temp_lag7'] = df['temp'].shift(7)
    df['temp_roll7'] = df['temp'].rolling(7, min_periods=1).mean().shift(1)

    # ensure numeric columns are forward/back filled for the last rows
    df = df.fillna(method="ffill").fillna(method="bfill")

    # If any expected feature is missing, add zeros (safe fallback)
    for col in features:
        if col not in df.columns:
            df[col] = 0.0

    # need at least SEQ_LEN rows
    if len(df) < SEQ_LEN:
        raise ValueError(f"Need at least {SEQ_LEN} rows to predict next day (have {len(df)}).")

    # build the feature array for the whole df, then take last SEQ_LEN rows
    arr = df[features].values.astype(float)
    # scale using saved scaler
    scaled_all = scaler.transform(arr)
    seq_scaled = scaled_all[-SEQ_LEN:]  # (seq_len, n_features)

    seq_t = torch.tensor(seq_scaled.astype("float32")).unsqueeze(0).to(DEVICE)  # (1, seq_len, n_features)

    model = LSTMRegressor(n_features=seq_scaled.shape[1])
    if not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError("Model weights not found. Train the model first.")
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(seq_t).cpu().numpy().reshape(-1, 1)

    # inverse transform (pred is temp only)
    try:
        pred = scaler.inverse_transform(pred_scaled)[:, 0][0]
    except Exception:
        tmp = np.zeros((1, scaler.n_features_in_))
        tmp[0, 0] = pred_scaled[0, 0]
        pred = scaler.inverse_transform(tmp)[0, 0]

    return float(pred)

if __name__ == "__main__":
    print(f"Predicted next-day temperature: {predict_next():.3f} °C")
