# src/train_lstm_pytorch.py
import os
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
from src.utils import ensure_dirs, load_weather_csv

# CONFIG
SEQ_LEN = 14
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
MODEL_DIR = "models"
MODEL_WEIGHTS = os.path.join(MODEL_DIR, "lstm_weather.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_and_cols.joblib")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ensure_dirs([MODEL_DIR])

# Dataset
class TimeSeriesDataset(Dataset):
    def __init__(self, array, seq_len=14):
        # array: numpy (N, features)
        self.seq_len = seq_len
        self.arr = array.astype(np.float32)
    def __len__(self):
        return len(self.arr) - self.seq_len
    def __getitem__(self, idx):
        x = self.arr[idx: idx + self.seq_len]     # (seq_len, features)
        y = self.arr[idx + self.seq_len, 0]       # target is column 0 (temp)
        return x, y

# Model
class LSTMRegressor(nn.Module):
    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(1)

# Data preparation (multivariate)
def prepare_data(path="data/weather.csv", target_col="temp"):
    df = load_weather_csv(path)
    # parse date and add seasonal features
    if "date" in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df['doy'] = df['date'].dt.dayofyear
        df['sin_doy'] = np.sin(2 * np.pi * df['doy'] / 365.25)
        df['cos_doy'] = np.cos(2 * np.pi * df['doy'] / 365.25)
    # lags & rolling
    df[f'{target_col}_lag1'] = df[target_col].shift(1)
    df[f'{target_col}_lag7'] = df[target_col].shift(7)
    df[f'{target_col}_roll7'] = df[target_col].rolling(7, min_periods=1).mean().shift(1)

    # choose features - always put target first for convenience
    features = [target_col, f'{target_col}_lag1', f'{target_col}_lag7', f'{target_col}_roll7', 'sin_doy', 'cos_doy']
    # include meteorological columns if present
    for col in ['humidity', 'pressure', 'wind_speed', 'rainfall']:
        if col in df.columns:
            features.append(col)

    df = df.dropna().reset_index(drop=True)
    values = df[features].values.astype(float)  # shape (N, n_features)

    scaler = MinMaxScaler()
    values_scaled = scaler.fit_transform(values)
    # Save scaler + feature names for prediction
    joblib.dump({"scaler": scaler, "features": features}, SCALER_PATH)
    return values_scaled, features

def train():
    print("Preparing data...")
    data_scaled, features = prepare_data()
    n_features = data_scaled.shape[1]
    dataset = TimeSeriesDataset(data_scaled, seq_len=SEQ_LEN)

    split_idx = int(0.8 * len(dataset))
    train_idx = list(range(0, split_idx))
    val_idx = list(range(split_idx, len(dataset)))

    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=BATCH_SIZE, shuffle=False)

    print(f"Train samples: {len(train_idx)}  Val samples: {len(val_idx)}  Features: {features}")

    model = LSTMRegressor(n_features=n_features).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)            # (batch, seq_len, features)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        avg_train = float(np.mean(train_losses)) if train_losses else 0.0

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                out = model(xb)
                val_losses.append(float(criterion(out, yb).item()))
        avg_val = float(np.mean(val_losses)) if val_losses else 0.0

        print(f"Epoch {epoch}/{EPOCHS}  train_loss={avg_train:.6f}  val_loss={avg_val:.6f}")

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), MODEL_WEIGHTS)

    print("Training finished. Best val loss:", best_val)
    print("Saved model to:", MODEL_WEIGHTS)

if __name__ == "__main__":
    train()
