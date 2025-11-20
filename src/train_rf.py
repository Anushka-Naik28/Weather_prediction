# src/train_rf.py
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.utils import load_weather_csv, ensure_dirs

MODEL_DIR = "models"
ensure_dirs([MODEL_DIR])

def prepare_df(path="data/weather.csv", target="temp"):
    df = load_weather_csv(path)
    if "date" in df.columns:
        df = df.sort_values("date").reset_index(drop=True)
    # simple features: lag1, lag7, rolling7mean
    df["lag1"] = df[target].shift(1)
    df["lag7"] = df[target].shift(7)
    df["roll7"] = df[target].rolling(7, min_periods=1).mean().shift(1)
    df = df.dropna().reset_index(drop=True)
    X = df[["lag1","lag7","roll7"]].values
    y = df[target].values
    return X, y

def train():
    X, y = prepare_df()
    if len(X) == 0:
        print("Not enough data for training RF.")
        return
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    print("RF Validation MAE:", round(mae,4), "RMSE:", round(rmse,4))
    joblib.dump({"model": model, "features": ["lag1","lag7","roll7"]}, os.path.join(MODEL_DIR, "rf_model.joblib"))
    print("Saved RF model to models/rf_model.joblib")

if __name__ == "__main__":
    train()
