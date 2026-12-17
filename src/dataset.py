import numpy as np
import pandas as pd
from features import build_dataset, clean_and_featurize

FEATURES = [
    "aqi_clean", "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "surface_pressure", "precipitation", "hour_sin", "hour_cos",
    "doy_sin", "doy_cos", "wind_dir_sin", "wind_dir_cos",
]
TARGET = "aqi_clean"
IN_LEN, OUT_LEN = 168, 24   # 7 din input, 24 ghante output

def make_windows(df, in_len=IN_LEN, out_len=OUT_LEN):
    Xv = df[FEATURES].to_numpy(dtype="float32")
    yv = df[TARGET].to_numpy(dtype="float32")
    X, y, t0 = [], [], []
    for i in range(in_len, len(df) - out_len + 1):
        x, tgt = Xv[i - in_len:i], yv[i:i + out_len]
        if np.isnan(x).any() or np.isnan(tgt).any():
            continue                      # NaN wale windows hata do
        X.append(x); y.append(tgt); t0.append(df.index[i])
    return np.stack(X), np.stack(y), pd.DatetimeIndex(t0)

def split_by_time(X, y, t, train_end, val_end):
    step = pd.Timedelta(hours=OUT_LEN)
    tr = (t + step) <= pd.Timestamp(train_end)             # target train_end se pehle khatam
    va = (t >= pd.Timestamp(train_end)) & ((t + step) <= pd.Timestamp(val_end))
    te = t >= pd.Timestamp(val_end)
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])

def fit_scaler(X_train):
    flat = X_train.reshape(-1, X_train.shape[-1])
    return flat.mean(0), flat.std(0) + 1e-8   # sirf train se fit

def apply_scaler(X, mean, std):
    return (X - mean) / std

if __name__ == "__main__":
    raw = build_dataset()
    df = clean_and_featurize(raw)
    X, y, t = make_windows(df)
    print("Total windows:", X.shape, y.shape)

    # 2022-only smoke test dates; 2023-24 aane pe badal dena
    train, val, test = split_by_time(X, y, t, "2022-10-01", "2022-11-15")
    for name, (Xs, ys) in zip(["train", "val", "test"], [train, val, test]):
        # persistence: last observed AQI ko 24 ghante tak repeat
        pred = np.repeat(Xs[:, -1:, 0], OUT_LEN, axis=1)
        mae = np.abs(pred - ys).mean()
        print(f"{name:5} | windows {len(Xs):5} | persistence MAE {mae:.1f}")

    mean, std = fit_scaler(train[0])
    print("Scaler fit on train only:", mean[:2].round(1), std[:2].round(1))