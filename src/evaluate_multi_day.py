# src/evaluate_multi_day.py
"""
Evaluate multi-day forecasts.

Usage:
    python -m src.evaluate_multi_day --days 7

This script:
 - Loads data/weather.csv
 - Loads saved scaler+features (models/scaler_and_cols.joblib or alternatives)
 - Loads PyTorch LSTM weights saved by train_lstm_pytorch
 - Fits simple LinearRegression models for exogenous features on training data
 - For each valid start point in the test set, produces an N-day forecast (realistic recursive)
 - Compares predicted temps to actual temps, computes MAE/RMSE per horizon
 - Saves result plots in models/
"""
import os
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
import torch

from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN, MODEL_DIR, MODEL_WEIGHTS, SCALER_PATH
from src.utils import load_weather_csv, ensure_dirs

ensure_dirs([MODEL_DIR])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_scaler_and_features():
    # try known names
    candidates = [SCALER_PATH,
                  os.path.join(MODEL_DIR, "scaler_and_cols.joblib"),
                  os.path.join(MODEL_DIR, "scaler.pkl"),
                  os.path.join(MODEL_DIR, "scaler.joblib")]
    for p in candidates:
        if p and os.path.exists(p):
            obj = joblib.load(p)
            if isinstance(obj, dict) and "scaler" in obj:
                return obj["scaler"], obj.get("features"), p
            else:
                # assume plain scaler and no features list
                return obj, None, p
    raise FileNotFoundError(f"No scaler found. Looked at: {candidates}")


def prepare_df_for_features(df):
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["doy"] = df["date"].dt.dayofyear
        df["sin_doy"] = np.sin(2 * np.pi * df["doy"] / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    # target lags/rolling used in training
    df["temp_lag1"] = df["temp"].shift(1)
    df["temp_lag7"] = df["temp"].shift(7)
    df["temp_roll7"] = df["temp"].rolling(7, min_periods=1).mean().shift(1)
    df = df.ffill().bfill().fillna(0.0)
    return df


def find_exogs(feature_list):
    core = {"temp", "temp_lag1", "temp_lag7", "temp_roll7", "sin_doy", "cos_doy", "doy"}
    return [f for f in (feature_list or []) if f not in core]


def fit_exog_models(train_df, exog_list):
    models = {}
    for ex in exog_list:
        if ex not in train_df.columns:
            continue
        tmp = pd.DataFrame({
            "y": train_df[ex],
            "lag1": train_df[ex].shift(1),
            "lag7": train_df[ex].shift(7)
        })
        if "sin_doy" in train_df.columns and "cos_doy" in train_df.columns:
            tmp["sin_doy"] = train_df["sin_doy"]
            tmp["cos_doy"] = train_df["cos_doy"]
        tmp = tmp.dropna()
        if len(tmp) < 10:
            continue
        X = tmp.drop(columns=["y"]).values
        y = tmp["y"].values
        lr = LinearRegression()
        lr.fit(X, y)
        models[ex] = lr
    return models


def predict_exogs_one_step(cur_df, exog_models, exog_list, future_date=None):
    preds = {}
    last_idx = len(cur_df) - 1
    for ex in exog_list:
        if ex not in cur_df.columns:
            preds[ex] = 0.0
            continue
        model = exog_models.get(ex)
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


def realistic_recursive_forecast_from_index(full_df, scaler, features, model, start_idx, horizon, exog_models):
    """
    Starting from index = start_idx in full_df (this index is a time index into full_df),
    produce horizon-day forecast for temperature using realistic recursive method.
    Returns list length=horizon of predicted temperatures (original scale).
    """
    df = full_df.copy()
    # We'll construct cur_df starting at 0..start_idx (inclusive) to provide history
    cur_df = df.iloc[: start_idx + 1].copy().reset_index(drop=True)
    # ensure features exist in cur_df
    for c in (features or ["temp"]):
        if c not in cur_df.columns:
            cur_df[c] = 0.0

    preds = []
    last_date = pd.to_datetime(full_df["date"].iloc[start_idx]) if "date" in full_df.columns else None

    for step in range(1, horizon + 1):
        future_date = (last_date + pd.Timedelta(days=step)).date() if last_date is not None else None

        # predict exogenous features for next day
        exog_list = find_exogs(features)
        exog_preds = predict_exogs_one_step(cur_df, exog_models, exog_list, future_date=future_date)

        # build next row based on last row values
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

        # placeholder temp = last temp (will be replaced by LSTM prediction)
        new_row["temp"] = float(cur_df["temp"].iloc[-1])

        for ex, v in exog_preds.items():
            new_row[ex] = v

        new_row["temp_lag1"] = float(cur_df["temp"].iloc[-1])
        new_row["temp_lag7"] = float(cur_df["temp"].iloc[-7]) if len(cur_df) >= 7 else float(cur_df["temp"].iloc[0])
        new_row["temp_roll7"] = float(cur_df["temp"].rolling(7, min_periods=1).mean().iloc[-1])

        # append new_row
        new_row_df = pd.DataFrame([new_row])
        cur_df = pd.concat([cur_df, new_row_df], ignore_index=True)

        # build features matrix and scale
        arr = cur_df[features].values.astype(float)
        scaled = scaler.transform(arr)
        if len(scaled) < SEQ_LEN:
            # cannot predict
            preds.append(float(cur_df["temp"].iloc[-1]))
            continue
        seq = scaled[-SEQ_LEN:]
        seq_t = torch.tensor(seq.astype("float32")).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred_scaled = model(seq_t).cpu().numpy().reshape(-1, 1)
        # inverse transform pred (pad if needed)
        try:
            pred_temp = scaler.inverse_transform(pred_scaled)[:, 0][0]
        except Exception:
            tmp = np.zeros((1, scaler.n_features_in_))
            tmp[0, 0] = pred_scaled[0, 0]
            pred_temp = scaler.inverse_transform(tmp)[0, 0]
        # set predicted temp into last row
        cur_df.at[len(cur_df) - 1, "temp"] = float(pred_temp)
        preds.append(float(pred_temp))

    return preds


def evaluate_multi_day(horizon=7):
    # load data
    df = load_weather_csv("data/weather.csv")
    if "temp" not in df.columns:
        raise RuntimeError("data/weather.csv must contain 'temp' column")

    df = prepare_df_for_features(df)

    # load scaler and features
    scaler, features, scaler_path = load_scaler_and_features()
    if features is None:
        # fallback: only temp
        features = ["temp"]

    # rebuild features columns for df (ensures columns exist)
    for c in features:
        if c not in df.columns:
            df[c] = 0.0

    # Determine train/test split (same as training: 80% train used earlier)
    n_total = len(df)
    start_split = int(0.8 * n_total)  # first index of validation/test
    # We'll evaluate starting points within the test set such that horizon fits inside test set
    valid_starts = list(range(start_split - 1, n_total - horizon))  # start at start_split-1 to have history
    if len(valid_starts) == 0:
        raise RuntimeError("Not enough data for multi-day evaluation. Need more rows or reduce horizon.")

    # Fit exogenous models on training data only
    train_df = df.iloc[:start_split].reset_index(drop=True)
    exog_list = find_exogs(features)
    exog_models = fit_exog_models(train_df, exog_list)

    # Load model
    if not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError(f"LSTM weights not found at {MODEL_WEIGHTS}. Train first.")
    n_features = len(features)
    model = LSTMRegressor(n_features=n_features)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # For each start, generate horizon forecast and compare to actuals
    all_preds = []  # list of arrays shape (horizon,)
    all_truths = []  # same shape

    for start in valid_starts:
        preds = realistic_recursive_forecast_from_index(df, scaler, features, model, start, horizon, exog_models)
        # truths are df['temp'] at start+1..start+horizon
        truths = df["temp"].iloc[start + 1: start + 1 + horizon].values.astype(float)
        if len(preds) != len(truths):
            # skip if incomplete
            continue
        all_preds.append(np.array(preds))
        all_truths.append(np.array(truths))

    if len(all_preds) == 0:
        raise RuntimeError("No valid forecasts produced (check data length).")

    P = np.vstack(all_preds)  # (num_starts, horizon)
    T = np.vstack(all_truths)

    # compute per-horizon metrics
    horizons = np.arange(1, P.shape[1] + 1)
    mae_per_h = np.mean(np.abs(P - T), axis=0)
    rmse_per_h = np.sqrt(np.mean((P - T) ** 2, axis=0))

    # overall (averaged across horizons)
    overall_mae = np.mean(np.abs(P - T))
    overall_rmse = np.sqrt(np.mean((P - T) ** 2))

    print(f"Multi-day evaluation over {len(all_preds)} starts, horizon={horizon}")
    print(f"Overall MAE: {overall_mae:.4f}, RMSE: {overall_rmse:.4f}")
    print("Per-horizon MAE / RMSE:")
    for h, m, r in zip(horizons, mae_per_h, rmse_per_h):
        print(f" Day+{h}: MAE={m:.4f}, RMSE={r:.4f}")

    # Save horizon errors plot
    fig1 = os.path.join(MODEL_DIR, f"multi_day_horizon_errors.png")
    plt.figure(figsize=(8, 4))
    plt.plot(horizons, mae_per_h, marker="o", label="MAE")
    plt.plot(horizons, rmse_per_h, marker="s", label="RMSE")
    plt.xlabel("Horizon (days)")
    plt.ylabel("Error")
    plt.title("Multi-day forecast error vs horizon")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fig1)
    plt.close()
    print(f"Saved horizon error plot to: {fig1}")

    # Save sample predicted vs actual (pick middle start)
    mid = len(all_preds) // 2
    sample_pred = P[mid]
    sample_truth = T[mid]
    fig2 = os.path.join(MODEL_DIR, f"multi_day_sample_prediction.png")
    plt.figure(figsize=(8, 4))
    x = horizons
    plt.plot(x, sample_truth, marker="o", label="Actual")
    plt.plot(x, sample_pred, marker="s", label="Predicted")
    plt.xlabel("Horizon (days)")
    plt.ylabel("Temperature")
    plt.title("Sample multi-day predicted vs actual")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fig2)
    plt.close()
    print(f"Saved sample prediction plot to: {fig2}")

    return {
        "overall_mae": overall_mae,
        "overall_rmse": overall_rmse,
        "mae_per_h": mae_per_h,
        "rmse_per_h": rmse_per_h,
        "horizon_plot": fig1,
        "sample_plot": fig2,
        "num_starts": len(all_preds)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7, dest="horizon")
    args = parser.parse_args()

    res = evaluate_multi_day(horizon=args.horizon)
    # done; details already printed and plots saved


if __name__ == "__main__":
    main()
