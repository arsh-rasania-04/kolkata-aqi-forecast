import numpy as np
from train import TRAIN_END, VAL_END, ROOT, ensemble_predict
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from features import build_dataset, clean_and_featurize
from dataset import make_windows, split_by_time, fit_scaler, apply_scaler, OUT_LEN
from model import LSTMForecaster
from train import TRAIN_END, VAL_END, ROOT, predict

HORIZONS = [1, 6, 12, 24]
LAGS = [0, 2, 5, 11, 23, 47, 167]  # hours before the last observed hour


def tabular(X):
    """Flatten a window into hand-made features for the tree model."""
    last = X[:, -1, :]                                          # all features at the last hour
    lags = np.stack([X[:, -1 - k, 0] for k in LAGS], axis=1)    # AQI lags
    roll24 = X[:, -24:, 0].mean(1, keepdims=True)
    roll168 = X[:, :, 0].mean(1, keepdims=True)
    return np.hstack([last, lags, roll24, roll168])


def main():
    df = clean_and_featurize(build_dataset())
    X, y, t = make_windows(df)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_time(X, y, t, TRAIN_END, VAL_END)

    mean, std = fit_scaler(Xtr)
    m0, s0 = mean[0], std[0]
    scale = lambda a: apply_scaler(a, mean, std).astype("float32")

    models = []
    for path in sorted((ROOT / "artifacts").glob("final_seed*.pt")):
        m = LSTMForecaster(n_features=Xtr.shape[-1], out_len=OUT_LEN)
        m.load_state_dict(torch.load(path))
        models.append(m)

    # one gradient boosting model per horizon, trained on the train split only
    gbm = {}
    for h in HORIZONS:
        m = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=300, learning_rate=0.05,
            max_depth=4, early_stopping=False, random_state=42,
        )
        m.fit(tabular(Xtr), ytr[:, h - 1] - Xtr[:, -1, 0])  # learn the change, not the level
        gbm[h] = m

    for name, Xr, ys in [("TEST", Xte, yte)]:
        lstm_pred = ensemble_predict(models, scale(Xr), m0, s0)
        print(f"\n{name}: horizon | persistence | GBM | LSTM")
        for h in HORIZONS:
            p = np.abs(Xr[:, -1, 0] - ys[:, h - 1]).mean()
            g = np.abs(gbm[h].predict(tabular(Xr)) + Xr[:, -1, 0] - ys[:, h - 1]).mean()
            l = np.abs(lstm_pred[:, h - 1] - ys[:, h - 1]).mean()
            print(f"{h:>3}h | {p:11.2f} | {g:5.2f} | {l:5.2f}")


if __name__ == "__main__":
    main()