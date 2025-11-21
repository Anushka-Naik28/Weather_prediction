# app.py (replace existing app.py with this)
import os
import joblib
import pandas as pd
import torch
import numpy as np
import inspect
from flask import Flask, render_template, request
import matplotlib
matplotlib.use("Agg")   # use non-GUI backend so matplotlib won't try to open windows
import matplotlib.pyplot as plt

# Try to import external recursive_forecast if provided
# don't try to use external implementation (use internal fallback instead)
recursive_forecast_impl = None

# Try to import model class and constants from training module
try:
    from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN, MODEL_WEIGHTS, SCALERS_PATH, FEATURES_PATH
except Exception:
    try:
        from src.train_lstm_pytorch import LSTMRegressor, SEQ_LEN
    except Exception:
        class LSTMRegressor(torch.nn.Module):
            def __init__(self, input_size=1):
                super().__init__()
            def forward(self, x):
                return torch.zeros((x.size(0), 1))
        SEQ_LEN = 7
    MODEL_WEIGHTS = os.path.join("models", "lstm_weather.pth")
    SCALERS_PATH = os.path.join("models", "scalers.joblib")
    FEATURES_PATH = os.path.join("models", "feature_cols.joblib")

app = Flask(__name__, template_folder="templates", static_folder="static")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load scalers & feature list safely
scalers = None
feature_cols = None
if os.path.exists(SCALERS_PATH) and os.path.exists(FEATURES_PATH):
    try:
        scalers = joblib.load(SCALERS_PATH)
        feature_cols = joblib.load(FEATURES_PATH)
        print("Loaded scalers and feature columns.")
    except Exception as e:
        print("Warning loading scalers/features:", e)
        scalers = None
        feature_cols = None
else:
    print("Scalers or feature file missing; will use persistence fallback if needed.")

# Load model safely
model = None
if os.path.exists(MODEL_WEIGHTS) and feature_cols is not None:
    try:
        model = LSTMRegressor(input_size=len(feature_cols))
        model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
        model.to(device)
        model.eval()
        print("Loaded LSTM model.")
    except Exception as e:
        print("Warning loading model weights:", e)
        model = None
else:
    print("Model weights not found or feature list missing; using fallback behavior.")

DATA_CSV = "weather.csv"
os.makedirs("static", exist_ok=True)

def persistence_forecast(df, days):
    last_temp = float(df["temp"].iloc[-1])
    return [round(last_temp, 3) for _ in range(days)], None
def call_forecast(df, scalers_obj, feature_cols_list, model_obj, days, seq_len=SEQ_LEN):
    """
    Robust wrapper to call imported recursive_forecast (if available) by
    matching parameter names via inspection. Saves plot into static folder
    and returns only the filename for use with url_for('static', filename=...).
    """
    plot_filename = f"forecast_next_{days}.png"
    full_plot_path = os.path.join(app.static_folder, plot_filename)

    # 1) Try imported implementation by building kwargs dynamically
    if recursive_forecast_impl is not None:
        try:
            sig = inspect.signature(recursive_forecast_impl)
            kwargs = {}
            for pname in sig.parameters.keys():
                low = pname.lower()
                if low in ("df", "data", "dataframe"):
                    kwargs[pname] = df
                elif "scaler" in low or "scalers" in low:
                    kwargs[pname] = scalers_obj
                elif "feature" in low:
                    kwargs[pname] = feature_cols_list
                elif "model" in low:
                    kwargs[pname] = model_obj
                elif "day" in low and ("days" == low or "n_days" == low or "days" in low):
                    kwargs[pname] = days
                elif "seq" in low or "seq_len" in low:
                    kwargs[pname] = seq_len
                elif "device" == low:
                    kwargs[pname] = device
                elif "save" in low or "plot" in low or "save_plot_path" == low:
                    # pass the full path where the implementation can save the image
                    kwargs[pname] = full_plot_path

            # call with kwargs if any; else try positional fallback
            if kwargs:
                result = recursive_forecast_impl(**kwargs)
            else:
                # last resort: try common positional orders
                try:
                    result = recursive_forecast_impl(df, scalers_obj, feature_cols_list, model_obj, days)
                except Exception:
                    result = recursive_forecast_impl(df, days)

            # normalize result -> expect (preds, plot_path_or_None)
            if isinstance(result, tuple) and len(result) >= 1:
                preds = result[0]
                returned_plot = result[1] if len(result) > 1 else None
            else:
                # if function returned only preds
                preds = result
                returned_plot = None

            # if implementation saved a file and returned a full path, convert to filename
            if returned_plot:
                # if returned_plot is a full path, extract basename
                fname = os.path.basename(returned_plot)
                # if file is already in static folder but we passed full_plot_path, ensure filename exists
                if os.path.exists(os.path.join(app.static_folder, fname)):
                    return list(preds), fname
                # if returned_plot is not present, but we passed full_plot_path, check that file exists
                if os.path.exists(full_plot_path):
                    return list(preds), plot_filename
                # else return preds and None
                return list(preds), None
            else:
                # If we asked impl to save at full_plot_path, and it created it, return filename
                if os.path.exists(full_plot_path):
                    return list(preds), plot_filename
                return list(preds), None

        except Exception as e:
            print("Imported recursive_forecast exists but signature attempts failed:", e)

    # 2) Fallbacks: if no model/scalers -> persistence
    if scalers_obj is None or model_obj is None or feature_cols_list is None:
        last_temp = float(df["temp"].iloc[-1])
        return [round(last_temp, 3) for _ in range(days)], None

    # 3) Internal forecasting (same as before) and save plot to static folder (return filename)
    try:
        df2 = df.copy()
        df2["date"] = pd.to_datetime(df2["date"], dayfirst=True, errors="coerce")
        df2 = df2.sort_values("date").reset_index(drop=True)
        df2["temp_lag1"] = df2["temp"].shift(1)
        df2["temp_lag7"] = df2["temp"].shift(7)
        df2["temp_roll7"] = df2["temp"].rolling(window=7, min_periods=1).mean()
        doy = df2["date"].dt.dayofyear.fillna(0).astype(int)
        df2["sin_doy"] = np.sin(2 * np.pi * doy / 365.0)
        df2["cos_doy"] = np.cos(2 * np.pi * doy / 365.0)
        df2 = df2.ffill().bfill().fillna(0.0)

        seq_rows = []
        last_idx = len(df2) - 1
        for i in range(seq_len):
            r = df2.iloc[last_idx - seq_len + 1 + i]
            seq_rows.append([r[c] for c in feature_cols_list])
        cur_seq = np.array(seq_rows, dtype=np.float32)

        scaler_X = scalers_obj["scaler_X"]
        scaler_y = scalers_obj["scaler_y"]

        preds = []
        for _ in range(days):
            X_scaled = scaler_X.transform(cur_seq)
            X_in = torch.from_numpy(X_scaled).unsqueeze(0).to(device)
            with torch.no_grad():
                y_scaled = model_obj(X_in).cpu().numpy().reshape(-1, 1)
            y_real = scaler_y.inverse_transform(y_scaled)[0, 0]
            preds.append(round(float(y_real), 3))

            idx_temp = feature_cols_list.index("temp")
            last_row = cur_seq[-1].copy()
            last_row[idx_temp] = y_real
            last_row[feature_cols_list.index("temp_lag1")] = cur_seq[-1][idx_temp]
            prev_temps = [r[idx_temp] for r in cur_seq]
            roll7 = (sum(prev_temps) - prev_temps[0] + y_real) / max(len(prev_temps), 1)
            last_row[feature_cols_list.index("temp_roll7")] = roll7
            cur_seq = np.vstack([cur_seq[1:], last_row])

        # save plot to static folder (use non-gui backend)
        try:
            plt.figure(figsize=(6, 3))
            plt.plot(range(1, days + 1), preds, marker="o")
            plt.title(f"Next {days} day forecast")
            plt.xlabel("Day")
            plt.ylabel("Temperature (°C)")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(full_plot_path)   # save to static folder
            plt.close()
            return preds, plot_filename
        except Exception as e:
            print("Could not save plot:", e)
            return preds, None

    except Exception as e:
        print("Internal forecast error:", e)
        # final persistence fallback
        last_temp = float(df["temp"].iloc[-1])
        return [round(last_temp, 3) for _ in range(days)], None

@app.route("/", methods=["GET", "POST"])
def index():
    pred = None              # what we send to template (only the selected day's prediction)
    full_preds = None        # full list returned from forecast (kept so we can build selector)
    plot_path = None
    days = 7
    selected_day = 1
    msg = None

    if request.method == "POST":
        # get requested horizon and selected day
        try:
            days = int(request.form.get("days", 7))
        except Exception:
            days = 7
        try:
            selected_day = int(request.form.get("select_day", 1))
        except Exception:
            selected_day = 1
        # clamp selected_day to [1, days]
        if selected_day < 1:
            selected_day = 1
        if selected_day > days:
            selected_day = days

    # load data and run forecasts
    if not os.path.exists(DATA_CSV):
        msg = f"Data file not found: {DATA_CSV}. Place weather.csv in project root."
    else:
        try:
            df = pd.read_csv(DATA_CSV)
            preds, plot_path = call_forecast(df, scalers, feature_cols, model, days, seq_len=SEQ_LEN)
            full_preds = preds
            # safety: ensure list length matches days (if not, adjust)
            if not isinstance(full_preds, list):
                full_preds = list(full_preds)
            if len(full_preds) < days:
                # pad with last value
                lastv = full_preds[-1] if full_preds else 0.0
                while len(full_preds) < days:
                    full_preds.append(lastv)
            # Now choose only the selected day to display
            sel_idx = max(0, min(len(full_preds) - 1, selected_day - 1))
            pred = [full_preds[sel_idx]]
        except Exception as e:
            print("Error generating forecast:", e)
            msg = f"Forecast error: {e}"
            pred = None

    # provide info for template: total days available and selected index
    available_days = days if full_preds is None else len(full_preds)
    return render_template(
        "index.html",
        pred=pred,
        full_preds=full_preds,
        plot_path=plot_path,
        days=available_days,
        selected_day=selected_day,
        msg=msg,
        model_loaded=(model is not None and scalers is not None),
    )

if __name__ == "__main__":
    print("Routes:", app.url_map)
    app.run(debug=True)
