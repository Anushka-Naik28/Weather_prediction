# src/train_lstm_pytorch.py
import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# Config / Paths / Constants
# -----------------------------
SEQ_LEN = 7
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_WEIGHTS = os.path.join(MODEL_DIR, "lstm_weather.pth")
SCALERS_PATH = os.path.join(MODEL_DIR, "scalers.joblib")      # dict with scaler_X and scaler_y
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_cols.joblib")
DATA_PATH = "weather.csv"  # default data path (put your CSV here)

RAW_FEATURE_COLS = ["temp", "humidity", "pressure", "wind_speed"]

# -----------------------------
# Model
# -----------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# -----------------------------
# Helpers
# -----------------------------
def prepare_features(df):
    """Parse date (day-first), create lag/rolling/seasonal features, fill na, return df and feature order list."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    if df["date"].isna().any():
        df["date"] = pd.to_datetime(df["date"].astype(str), dayfirst=True, errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)

    # Derived features
    df["temp_lag1"] = df["temp"].shift(1)
    df["temp_lag7"] = df["temp"].shift(7)
    df["temp_roll7"] = df["temp"].rolling(window=7, min_periods=1).mean()
    doy = df["date"].dt.dayofyear.fillna(0).astype(int)
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.0)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.0)

    # ensure raw feature columns exist
    for c in RAW_FEATURE_COLS:
        if c not in df.columns:
            df[c] = 0.0

    df = df.ffill().bfill().fillna(0.0)

    feature_cols = [
        "temp", "temp_lag1", "temp_lag7", "temp_roll7",
        "sin_doy", "cos_doy", "humidity", "pressure", "wind_speed"
    ]
    return df, feature_cols

class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def train_from_csv(csv_path=DATA_PATH, seq_len=SEQ_LEN, epochs=30,
                   batch_size=16, lr=1e-3, device=None):
    """Train LSTM from CSV. Saves model, scalers and features."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path} — put your weather.csv in project root or change DATA_PATH.")

    df = pd.read_csv(csv_path)
    df, feature_cols = prepare_features(df)

    X_all = df[feature_cols].values
    y_all = df["temp"].values.reshape(-1, 1)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X_all)
    y_scaled = scaler_y.fit_transform(y_all)

    # save scalers and feature order
    joblib.dump({"scaler_X": scaler_X, "scaler_y": scaler_y}, SCALERS_PATH)
    joblib.dump(feature_cols, FEATURES_PATH)

    # build sequences
    sequences = []
    labels = []
    for i in range(len(X_scaled) - seq_len):
        sequences.append(X_scaled[i:i+seq_len])
        labels.append(y_scaled[i+seq_len])

    sequences = np.array(sequences)
    labels = np.array(labels)

    if len(sequences) == 0:
        raise ValueError(f"Not enough rows to create sequences (need >= {seq_len+1}). Found {len(X_scaled)} rows.")

    # split 80/20
    split = int(0.8 * len(sequences))
    X_train, X_val = sequences[:split], sequences[split:]
    y_train, y_val = labels[:split], labels[split:]

    train_ds = SequenceDataset(X_train, y_train)
    val_ds = SequenceDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    n_features = X_train.shape[2]
    model = LSTMRegressor(input_size=n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val = float("inf")
    for epoch in range(1, epochs+1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device); yb = yb.to(device)
                out = model(xb)
                val_losses.append(criterion(out, yb).item())

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), MODEL_WEIGHTS)

    print("Training finished. Best val loss:", best_val)
    print("Saved model to:", MODEL_WEIGHTS)
    return model, {"scaler_X": scaler_X, "scaler_y": scaler_y}, feature_cols

if __name__ == "__main__":
    # run training (this will also create models/scalers.joblib and feature_cols)
    train_from_csv()
