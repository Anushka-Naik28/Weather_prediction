# src/predict_multi_day_realistic.py
"""
Recursive multi-day forecast with simple exogenous forecasting (PyTorch version).
Works with the existing PyTorch LSTM (src.train_lstm_pytorch) and saved scaler+features file.
Run: python -m src.predict_multi_day_realistic --days 7
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.linear_model import LinearRegression

from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN, MODEL_DIR, MODEL_WEIGHTS, SCALER_PATH
from src.utils import load_weather_csv, ensure_dirs

ensure_dirs([MODEL_DIR])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Helper: try loading scaler object from common filenames
def load_scaler_obj():
    # SCALER_PATH comes from train_lstm_pytorch; try it first, else try alternatives
    candidates = [SCALER_PATH,
                  os.path.join(MODEL_DIR, "scaler_and_cols.joblib"),
                  os.path.join(MODEL_DIR, "scaler.pkl"),
                  os.path.join(MODEL_DIR, "scaler.joblib")]
    for p in candidates:
        if p and os.path.exists(p):
            return joblib.load(p), p
    raise FileNotFoundError(f"No scaler file found in {MODEL_DIR} (looked at {candidates}). Train first.")

def prepare_df(df):
    # ensure date and derived features
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["doy"] = df["date"].dt.dayofyear
        df["sin_doy"] = np.sin(2 * np.pi * df["doy"] / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    # lags & rolling for temp
    if "temp" not in df.columns:
        raise RuntimeError("data/weather.csv must contain column 'temp'")
    df["temp_lag1"] = df["temp"].shift(1)
    df["temp_lag7"] = df["temp"].shift(7)
    df["temp_roll7"] = df["temp"].rolling(7, min_periods=1).mean().shift(1)
    df = df.ffill().bfill().fillna(0.0)
    return df

def find_exogs(feature_list):
    # from feature list returned by scaler object, find exogenous feature names
    core = {"temp", "temp_lag1", "temp_lag7", "temp_roll7", "sin_doy", "cos_doy", "doy"}
    return [f for f in feature_list if f not in core]

def fit_exog_models(df, exog_list):
    models = {}
    for ex in exog_list:
        if ex not in df.columns:
            continue
        tmp = pd.DataFrame({
            "y": df[ex],
            "lag1": df[ex].shift(1),
            "lag7": df[ex].shift(7)
        })
        if "sin_doy" in df.columns and "cos_doy" in df.columns:
            tmp["sin_doy"] = df["sin_doy"]
            tmp["cos_doy"] = df["cos_doy"]
        tmp = tmp.dropna()
        if len(tmp) < 10:
            continue
        X = tmp.drop(columns=["y"]).values
        y = tmp["y"].values
        lr = LinearRegression()
        lr.fit(X, y)
        models[ex] = lr
    return models

def predict_exogs(cur_df, models, exog_list, future_date=None):
    preds = {}
    last_idx = len(cur_df) - 1
    for ex in exog_list:
        if ex not in cur_df.columns:
            preds[ex] = 0.0
            continue
        model = models.get(ex)
        if model is None:
            preds[ex] = float(cur_df[ex].iloc[-1])
            continue
        lag1 = float(cur_df[ex].iloc[last_idx])
        lag7 = float(cur_df[ex].iloc[last_idx - 6]) if last_idx - 6 >= 0 else float(cur_df[ex].iloc[0])
        X = [lag1, lag7]
        if "sin_doy" in cur_df.columns and "cos_doy" in cur_df.columns:
            if future_date is None:
                X.extend([float(cur_df["sin_doy"].iloc[-1]), float(cur_df["cos_doy"].iloc[-1])])
            else:
                doy = pd.to_datetime(future_date).dayofyear
                X.extend([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)])
        try:
            val = model.predict(np.array(X).reshape(1, -1))[0]
            preds[ex] = float(val)
        except Exception:
            preds[ex] = float(cur_df[ex].iloc[-1])
    return preds

def recursive_forecast_realistic(df, scaler, features, model, days=7):
    df = prepare_df(df.copy())
    if features is None:
        features = ["temp"]
    # ensure feature columns exist
    for c in features:
        if c not in df.columns:
            df[c] = 0.0

    exog_list = find_exogs(features)
    exog_models = fit_exog_models(df, exog_list)

    cur_df = df.copy()
    arr = cur_df[features].values.astype(float)
    cur_scaled = scaler.transform(arr)
    preds = []
    last_date = pd.to_datetime(df["date"].iloc[-1]) if "date" in df.columns else None

    for step in range(1, days + 1):
        future_date = (last_date + pd.Timedelta(days=step)).date() if last_date is not None else None
        exog_preds = predict_exogs(cur_df, exog_models, exog_list, future_date=future_date)

        # build new_row from last row, update exogs and seasonality and placeholder temp (will be replaced)
        last_row = cur_df.iloc[-1:].copy()
        new_row = last_row.iloc[0].to_dict()

        if future_date is not None:
            new_row["date"] = pd.to_datetime(future_date)
        if "doy" in cur_df.columns:
            if future_date is not None:
                doy = pd.to_datetime(future_date).dayofyear
                new_row["doy"] = doy
                new_row["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
                new_row["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

        # placeholder temp = last temp (will be overwritten)
        new_row["temp"] = float(cur_df["temp"].iloc[-1])
        # update exogs
        for ex in exog_list:
            new_row[ex] = exog_preds.get(ex, float(cur_df[ex].iloc[-1]) if ex in cur_df.columns else 0.0)

        # update lag features for temp
        new_row["temp_lag1"] = float(cur_df["temp"].iloc[-1])
        new_row["temp_lag7"] = float(cur_df["temp"].iloc[-7]) if len(cur_df) >= 7 else float(cur_df["temp"].iloc[0])
        new_row["temp_roll7"] = float(cur_df["temp"].rolling(7, min_periods=1).mean().iloc[-1])

        # append new row
        new_row_df = pd.DataFrame([new_row], columns=features)
        cur_df = pd.concat([cur_df, new_row_df], ignore_index=True)

        # scale and prepare sequence
        arr = cur_df[features].values.astype(float)
        scaled = scaler.transform(arr)
        if len(scaled) < SEQ_LEN:
            raise ValueError(f"Need at least {SEQ_LEN} rows; have {len(scaled)}")
        seq = scaled[-SEQ_LEN:]
        seq_t = torch.tensor(seq.astype("float32")).unsqueeze(0).to(DEVICE)

        # predict with LSTM
        with torch.no_grad():
            pred_scaled = model(seq_t).cpu().numpy().reshape(-1, 1)

        # inverse transform pred to temp
        try:
            pred_temp = scaler.inverse_transform(pred_scaled)[:, 0][0]
        except Exception:
            tmp = np.zeros((1, scaler.n_features_in_))
            tmp[0, 0] = pred_scaled[0, 0]
            pred_temp = scaler.inverse_transform(tmp)[0, 0]

        # set the predicted temp in the last row
        cur_df.at[len(cur_df) - 1, "temp"] = float(pred_temp)

        # update scaled array for next iter
        arr = cur_df[features].values.astype(float)
        cur_scaled = scaler.transform(arr)

        preds.append(float(pred_temp))

    return preds

def save_plot(preds, days):
    out_path = os.path.join(MODEL_DIR, f"lstm_future_{days}days_realistic_pytorch.png")
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(preds) + 1), preds, marker="o")
    plt.title(f"{days}-day realistic recursive forecast (PyTorch)")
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
    scaler_obj, scaler_path = load_scaler_obj()
    # scaler_obj may be dict or scaler
    if isinstance(scaler_obj, dict) and "scaler" in scaler_obj:
        scaler = scaler_obj["scaler"]
        features = scaler_obj.get("features")
    else:
        scaler = scaler_obj
        features = None

    if not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError(f"LSTM weights not found at {MODEL_WEIGHTS}. Train first.")

    n_features = len(features) if features is not None else 1
    model = LSTMRegressor(n_features=n_features)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    preds = recursive_forecast_realistic(df, scaler, features, model, days=args.days)
    print(f"Next {args.days} day predictions (realistic exog forecast):")
    for i, p in enumerate(preds, start=1):
        print(f"Day +{i}: {p:.3f} °C")

    png = save_plot(preds, args.days)
    print(f"Saved plot to: {png}")

if __name__ == "__main__":
    main()
