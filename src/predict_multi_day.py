# src/predict_multi_day.py
import argparse
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN, MODEL_DIR, MODEL_WEIGHTS, SCALER_PATH
from src.utils import load_weather_csv, ensure_dirs

ensure_dirs([MODEL_DIR])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_artifacts():
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}. Train first.")
    obj = joblib.load(SCALER_PATH)
    scaler = obj["scaler"] if isinstance(obj, dict) and "scaler" in obj else obj
    features = obj.get("features") if isinstance(obj, dict) else None
    if not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError(f"Model weights not found at {MODEL_WEIGHTS}. Train first.")
    n_features = len(features) if features is not None else 1
    model = LSTMRegressor(n_features=n_features)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return scaler, features, model

def prepare_df(df):
    # derived features used in training
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["doy"] = df["date"].dt.dayofyear
        df["sin_doy"] = np.sin(2 * np.pi * df["doy"] / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    df["temp_lag1"] = df["temp"].shift(1)
    df["temp_lag7"] = df["temp"].shift(7)
    df["temp_roll7"] = df["temp"].rolling(7, min_periods=1).mean().shift(1)
    # prefer explicit ffill / bfill to avoid deprecation warnings
    df = df.ffill().bfill().fillna(0.0)
    return df

def recursive_forecast(df, scaler, features, model, days=7):
    df = prepare_df(df.copy())
    if features is None:
        features = ["temp"]
    for col in features:
        if col not in df.columns:
            df[col] = 0.0

    arr = df[features].values.astype(float)
    scaled = scaler.transform(arr)

    preds = []
    cur_scaled = scaled.copy()
    cur_df = df.copy()

    for step in range(days):
        if len(cur_scaled) < SEQ_LEN:
            raise ValueError(f"Need at least {SEQ_LEN} rows of history; have {len(cur_scaled)}")
        seq = cur_scaled[-SEQ_LEN:]  # (seq_len, n_features)
        seq_t = torch.tensor(seq.astype("float32")).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred_scaled = model(seq_t).cpu().numpy().reshape(-1,1)

        # inverse transform prediction
        try:
            inv_pred = scaler.inverse_transform(pred_scaled)[:,0][0]
        except Exception:
            tmp = np.zeros((1, scaler.n_features_in_))
            tmp[0,0] = pred_scaled[0,0]
            inv_pred = scaler.inverse_transform(tmp)[0,0]

        preds.append(float(inv_pred))

        # Create new row for features: copy last row and set temp to inv_pred
        last_row_orig = cur_df[features].iloc[-1:].values.astype(float)  # (1, n_features)
        last_row_orig[0, 0] = inv_pred

        # Build a one-row DataFrame and concat (append removed in newer pandas)
        new_row_df = pd.DataFrame(last_row_orig, columns=features)
        cur_df = pd.concat([cur_df, new_row_df], ignore_index=True)

        # Scale the new row and append to cur_scaled
        new_scaled = scaler.transform(last_row_orig)
        cur_scaled = np.vstack([cur_scaled, new_scaled])

    return preds

def save_plot(preds, days):
    out_path = os.path.join(MODEL_DIR, f"lstm_future_{days}days.png")
    plt.figure(figsize=(8,4))
    plt.plot(range(1, len(preds)+1), preds, marker="o")
    plt.title(f"{days}-day recursive forecast (temperature)")
    plt.xlabel("Day ahead")
    plt.ylabel("Temperature (°C)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()

    df = load_weather_csv("data/weather.csv")
    scaler, features, model = load_artifacts()
    preds = recursive_forecast(df, scaler, features, model, days=args.days)
    print(f"Next {args.days} day predictions:")
    for i, v in enumerate(preds, start=1):
        print(f"Day +{i}: {v:.3f} °C")
    png = save_plot(preds, args.days)
    print(f"Saved plot to: {png}")

if __name__ == "__main__":
    main()