import numpy as np
import pandas as pd
import torch

from features import build_dataset, clean_and_featurize
from dataset import make_windows, split_by_time, fit_scaler, apply_scaler, OUT_LEN
from model import LSTMForecaster
from train import TRAIN_END, VAL_END, ROOT, predict

df = clean_and_featurize(build_dataset())
X, y, t = make_windows(df)
(Xtr, ytr), _, (Xte, yte) = split_by_time(X, y, t, TRAIN_END, VAL_END)
t_te = t[t >= pd.Timestamp(VAL_END)]  # same order as Xte

mean, std = fit_scaler(Xtr)
m0, s0 = mean[0], std[0]
model = LSTMForecaster(n_features=Xtr.shape[-1], out_len=OUT_LEN)
model.load_state_dict(torch.load(ROOT / "models" / "lstm.pt"))

pred = predict(model, apply_scaler(Xte, mean, std).astype("float32"), m0, s0)
pers = np.repeat(Xte[:, -1:, 0], OUT_LEN, axis=1)

res = pd.DataFrame({
    "month": t_te.month,
    "pers_mae": np.abs(pers - yte).mean(1),
    "lstm_mae": np.abs(pred - yte).mean(1),
    "pers_bias": (pers - yte).mean(1),   # positive = over-prediction
    "lstm_bias": (pred - yte).mean(1),
})
print(res.groupby("month").mean().round(2))

# mean AQI by month and year, to see how 2024 differs from 2022/2023
aqi = df["aqi_clean"]
print(aqi.groupby([aqi.index.month, aqi.index.year]).mean().unstack().round(0))