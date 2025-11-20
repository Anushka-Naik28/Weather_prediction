# app.py
from flask import Flask, render_template_string, request
import joblib
import torch
import numpy as np
import pandas as pd
from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN, MODEL_DIR, MODEL_WEIGHTS, SCALER_PATH
from src.utils import load_weather_csv, ensure_dirs
import os

app = Flask(__name__)
ensure_dirs([MODEL_DIR])

TEMPLATE = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8">
    <title>Weather Forecast Demo</title>
    <style>
      body { font-family: Arial, sans-serif; margin: 30px; }
      .card { padding: 18px; border: 1px solid #ddd; border-radius: 8px; max-width:600px; }
      button { padding: 8px 12px; font-size: 16px; }
    </style>
  </head>
  <body>
    <div class="card">
      <h2>Next-day temperature prediction (LSTM)</h2>
      <form method="post" action="/">
        <p>Uses the current <code>data/weather.csv</code> and the model in <code>models/</code>.</p>
        <button type="submit">Predict Next Day</button>
      </form>

      {% if pred is not none %}
        <h3>Predicted next-day temperature: {{ pred | round(2) }} °C</h3>
      {% endif %}

      <hr />
      <p><strong>Model info:</strong> {{ model_info }}</p>
      <p style="color:#666; font-size:0.9em">If the model/scaler failed to load you'll see an error message here.</p>
    </div>
  </body>
</html>
"""

def load_artifacts():
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}")
    obj = joblib.load(SCALER_PATH)
    scaler = obj["scaler"] if isinstance(obj, dict) and "scaler" in obj else obj
    features = obj.get("features") if isinstance(obj, dict) else None

    # Build model with correct input size
    n_features = len(features) if features is not None else 1
    model = LSTMRegressor(n_features=n_features)
    if not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError(f"Model weights not found at {MODEL_WEIGHTS}")
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location="cpu"))
    model.eval()
    return scaler, features, model

def predict_next_day_from_csv(scaler, features, model):
    df = load_weather_csv("data/weather.csv")
    df = df.copy()

    # ensure date parsed
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Create derived features used in training
    if "date" in df.columns:
        df['doy'] = df['date'].dt.dayofyear
        df['sin_doy'] = np.sin(2 * np.pi * df['doy'] / 365.25)
        df['cos_doy'] = np.cos(2 * np.pi * df['doy'] / 365.25)

    df['temp_lag1']  = df['temp'].shift(1)
    df['temp_lag7']  = df['temp'].shift(7)
    df['temp_roll7'] = df['temp'].rolling(7, min_periods=1).mean().shift(1)

    # fill missing values safely
    df = df.fillna(method="ffill").fillna(method="bfill").fillna(0.0)

    if features is None:
        feature_list = ["temp"]
    else:
        feature_list = features

    # ensure all feature columns exist
    for c in feature_list:
        if c not in df.columns:
            df[c] = 0.0

    arr = df[feature_list].values.astype(float)
    scaled_all = scaler.transform(arr)
    if len(scaled_all) < SEQ_LEN:
        raise ValueError(f"Need at least {SEQ_LEN} rows in data/weather.csv to predict (have {len(scaled_all)}).")
    seq_scaled = scaled_all[-SEQ_LEN:]
    seq_t = torch.tensor(seq_scaled.astype("float32")).unsqueeze(0)  # (1, seq_len, n_features)

    with torch.no_grad():
        pred_scaled = model(seq_t).cpu().numpy().reshape(-1, 1)

    # inverse transform prediction (handle multi-feature scaler)
    try:
        pred = scaler.inverse_transform(pred_scaled)[:, 0][0]
    except Exception:
        tmp = np.zeros((1, scaler.n_features_in_))
        tmp[0, 0] = pred_scaled[0, 0]
        pred = scaler.inverse_transform(tmp)[0, 0]

    return float(pred)

@app.route("/", methods=["GET", "POST"])
def index():
    pred = None
    model_info = ""
    try:
        scaler, features, model = load_artifacts()
        model_info = f"weights: {MODEL_WEIGHTS}, scaler: {SCALER_PATH}, features_count: {len(features) if features else 1}"
    except Exception as e:
        scaler = None
        features = None
        model = None
        model_info = f"Error loading model/scaler: {e}"

    if request.method == "POST":
        try:
            pred = predict_next_day_from_csv(scaler, features, model)
        except Exception as e:
            model_info = f"Prediction error: {e}"
            pred = None

    return render_template_string(TEMPLATE, pred=pred, model_info=model_info)

if __name__ == "__main__":
    # dev server
    app.run(host="127.0.0.1", port=7860, debug=True)
