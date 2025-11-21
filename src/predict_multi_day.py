# put this in src/predict_multi_day.py (or edit your app.py to use the same code)
import numpy as np
import pandas as pd
import torch

def recursive_forecast(df, scalers_dict, feature_cols, model, days=7, seq_len=7, device=None, save_plot_path=None):
    """
    scalers_dict should be {'scaler_X': scalerX, 'scaler_y': scalerY}
    feature_cols: list of feature column names in order (length 9)
    model: PyTorch model
    df: raw dataframe (must include feature_cols)
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    df = df.sort_values('date').reset_index(drop=True)

    # If scalers or model missing -> fallback: persistence
    if scalers_dict is None or model is None or feature_cols is None:
        last_temp = float(df['temp'].iloc[-1])
        return [round(last_temp, 3) for _ in range(days)], None

    scaler_X = scalers_dict['scaler_X']
    scaler_y = scalers_dict['scaler_y']
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # create features same as training
    df['temp_lag1'] = df['temp'].shift(1)
    df['temp_lag7'] = df['temp'].shift(7)
    df['temp_roll7'] = df['temp'].rolling(window=7, min_periods=1).mean()
    doy = df['date'].dt.dayofyear.fillna(0).astype(int)
    df['sin_doy'] = np.sin(2 * np.pi * doy / 365.0)
    df['cos_doy'] = np.cos(2 * np.pi * doy / 365.0)
    df = df.ffill().bfill().fillna(0.0)

    # Build last sequence (seq_len x n_features)
    n_features = len(feature_cols)
    last_idx = len(df) - 1
    seq_rows = []
    for i in range(seq_len):
        row = df.iloc[last_idx - seq_len + 1 + i]
        seq_rows.append([row[c] for c in feature_cols])
    cur_seq = np.array(seq_rows, dtype=np.float32)  # shape (seq_len, n_features)

    preds = []
    for _ in range(days):
        # scale using scaler_X (expects shape (n_samples, n_features))
        X_scaled = scaler_X.transform(cur_seq)  # shape (seq_len, n_features)
        X_in = torch.from_numpy(X_scaled).unsqueeze(0).to(device)  # (1, seq_len, n_features)
        with torch.no_grad():
            y_scaled = model(X_in).cpu().numpy().reshape(-1, 1)  # shape (1,1)
        # inverse scale to real temp
        y_real = scaler_y.inverse_transform(y_scaled)[0, 0]
        preds.append(round(float(y_real), 3))

        # prepare next sequence: shift and append new row
        # create next_row from last row but update 'temp', 'temp_lag1', 'temp_roll7' approximations
        last_row = cur_seq[-1].copy()
        # update temp -> predicted
        idx_temp = feature_cols.index('temp')
        last_row[idx_temp] = y_real
        # temp_lag1 becomes previous last temp (approx)
        last_row[feature_cols.index('temp_lag1')] = cur_seq[-1][idx_temp]
        # recompute temp_roll7 approx using previous temps from cur_seq plus predicted
        prev_temps = [r[idx_temp] for r in cur_seq]
        roll7 = (sum(prev_temps) - prev_temps[0] + y_real) / max(len(prev_temps),1)
        last_row[feature_cols.index('temp_roll7')] = roll7

        cur_seq = np.vstack([cur_seq[1:], last_row])

    return preds, save_plot_path
