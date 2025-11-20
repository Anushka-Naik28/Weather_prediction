# src/evaluate_and_plot.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

# imports from your training code
from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN, MODEL_DIR, MODEL_WEIGHTS, SCALER_PATH
from src.utils import load_weather_csv, ensure_dirs

from pathlib import Path

ensure_dirs([MODEL_DIR])
warnings.filterwarnings("ignore")

# RF artifact path
RF_PATH = os.path.join(MODEL_DIR, "rf_model.joblib")

def build_derived_features(df, target_col="temp"):
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df["doy"] = df["date"].dt.dayofyear
        df["sin_doy"] = np.sin(2 * np.pi * df["doy"] / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    # lags and rolling for target
    df[f"{target_col}_lag1"] = df[target_col].shift(1)
    df[f"{target_col}_lag7"] = df[target_col].shift(7)
    df[f"{target_col}_roll7"] = df[target_col].rolling(7, min_periods=1).mean().shift(1)
    return df

def eval_lstm(df, scaler_obj):
    # scaler_obj may be scaler or {"scaler":..., "features": [...]}
    if isinstance(scaler_obj, dict):
        scaler = scaler_obj.get("scaler")
        features = scaler_obj.get("features")
    else:
        scaler = scaler_obj
        features = None

    if features is None:
        # fallback: univariate temp only
        features = ["temp"]

    # ensure derived features present
    df_feat = build_derived_features(df, target_col="temp")

    # fill missing meteorological columns with 0 and ffill/backfill needed columns
    df_feat = df_feat.fillna(method="ffill").fillna(method="bfill").fillna(0.0)

    for col in features:
        if col not in df_feat.columns:
            df_feat[col] = 0.0

    arr = df_feat[features].values.astype(float)  # (N, n_features)
    # scale
    scaled = scaler.transform(arr)

    # Build sequences on scaled data but targets are from original temp column
    X_seqs = []
    y_trues = []
    for i in range(SEQ_LEN, len(scaled)):
        X_seqs.append(scaled[i-SEQ_LEN:i])
        y_trues.append(df_feat["temp"].values[i])  # original scale
    if len(X_seqs) == 0:
        print("Not enough rows to evaluate LSTM (need more than SEQ_LEN).")
        return None

    X_seqs = np.array(X_seqs)  # (samples, seq_len, n_features)
    # split same as training (80% train)
    split = int(0.8 * len(X_seqs))
    X_val = X_seqs[split:]
    y_val = np.array(y_trues)[split:]

    # load model with correct input size
    n_features = X_val.shape[2]
    model = LSTMRegressor(n_features=n_features)
    if not os.path.exists(MODEL_WEIGHTS):
        print("LSTM weights not found; skip LSTM evaluation.")
        return None
    model.load_state_dict(joblib.load(MODEL_WEIGHTS) if False else __import__("torch").load(MODEL_WEIGHTS, map_location="cpu"))
    # Use torch only for inference (avoid GPU complications)
    import torch
    model.to("cpu")
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_val.astype("float32"))
        preds_scaled = model(X_tensor).cpu().numpy().reshape(-1, 1)

    # inverse-transform preds (scaler expects n_features)
    try:
        inv_pred = scaler.inverse_transform(preds_scaled)[:, 0]
    except Exception:
        # pad zeros if scaler.n_features_in_ > 1
        tmp = np.zeros((len(preds_scaled), scaler.n_features_in_))
        tmp[:, 0] = preds_scaled[:, 0]
        inv_pred = scaler.inverse_transform(tmp)[:, 0]

    y_true = y_val
    mae = mean_absolute_error(y_true, inv_pred)
    mse = mean_squared_error(y_true, inv_pred)
    rmse = mse ** 0.5

    # plot
    out_png = os.path.join(MODEL_DIR, "lstm_val_plot.png")
    nplot = min(300, len(y_true))
    plt.figure(figsize=(10,4))
    plt.plot(y_true[-nplot:], label="Actual")
    plt.plot(inv_pred[-nplot:], label="Predicted")
    plt.title("LSTM: Actual vs Predicted (validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

    return {"mae": mae, "rmse": rmse, "plot": out_png}

def eval_rf(df):
    # RF used features: lag1, lag7, roll7 (from earlier RF training)
    df2 = build_derived_features(df, target_col="temp").dropna().reset_index(drop=True)
    if len(df2) < 10:
        print("Not enough rows for RF evaluation.")
        return None
    X = df2[["temp_lag1", "temp_lag7", "temp_roll7"]].values
    y = df2["temp"].values
    split = int(0.8 * len(X))
    X_test = X[split:]
    y_test = y[split:]
    if not os.path.exists(RF_PATH):
        print("RF model not found; skip RF evaluation.")
        return None
    rf_data = joblib.load(RF_PATH)
    model = rf_data["model"] if isinstance(rf_data, dict) and "model" in rf_data else rf_data
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5

    out_png = os.path.join(MODEL_DIR, "rf_val_plot.png")
    nplot = min(300, len(y_test))
    plt.figure(figsize=(10,4))
    plt.plot(y_test[-nplot:], label="Actual")
    plt.plot(y_pred[-nplot:], label="Predicted")
    plt.title("RF: Actual vs Predicted (validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

    return {"mae": mae, "rmse": rmse, "plot": out_png}

def main():
    # load CSV
    df = load_weather_csv("data/weather.csv")
    # ensure 'temp' exists
    if "temp" not in df.columns:
        raise ValueError("data/weather.csv must contain column 'temp' for evaluation.")

    # load scaler (try multiple paths)
    scaler_obj = None
    if os.path.exists(SCALER_PATH):
        scaler_obj = joblib.load(SCALER_PATH)
    else:
        # fallback: check common alternative filenames
        alt = os.path.join(MODEL_DIR, "scaler.pkl")
        if os.path.exists(alt):
            scaler_obj = joblib.load(alt)

    print("Starting evaluations...")

    if scaler_obj is not None:
        lstm_res = eval_lstm(df, scaler_obj)
        if lstm_res is not None:
            print(f"LSTM Validation -> MAE: {lstm_res['mae']:.4f}, RMSE: {lstm_res['rmse']:.4f}")
            print(f"LSTM plot saved to: {lstm_res['plot']}")
    else:
        print("No scaler file found; cannot evaluate LSTM.")

    rf_res = eval_rf(df)
    if rf_res is not None:
        print(f"RF Validation -> MAE: {rf_res['mae']:.4f}, RMSE: {rf_res['rmse']:.4f}")
        print(f"RF plot saved to: {rf_res['plot']}")

    print("Evaluation complete.")

if __name__ == '__main__':
    main()
