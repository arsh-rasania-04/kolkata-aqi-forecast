from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from features import build_dataset, clean_and_featurize
from dataset import make_windows, split_by_time, fit_scaler, apply_scaler, OUT_LEN
from model import LSTMForecaster

ROOT = Path(__file__).resolve().parent.parent
TRAIN_END, VAL_END = "2023-09-01", "2023-12-01"  # update when 2023-24 data is added
EPOCHS, PATIENCE, BATCH, LR = 40, 6, 64, 1e-3


def predict(model, X, mean0, std0, bs=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            outs.append(model(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(outs) * std0 + mean0  # back to real AQI units


def persistence_mae(X_raw, y):
    pred = np.repeat(X_raw[:, -1:, 0], OUT_LEN, axis=1)
    return np.abs(pred - y).mean()


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    df = clean_and_featurize(build_dataset())
    X, y, t = make_windows(df)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_time(X, y, t, TRAIN_END, VAL_END)

    mean, std = fit_scaler(Xtr)
    m0, s0 = mean[0], std[0]  # aqi_clean is feature 0 and also the target

    def scale(a):
        return apply_scaler(a, mean, std).astype("float32")

    Xtr_s, Xva_s, Xte_s = scale(Xtr), scale(Xva), scale(Xte)
    ytr_s = ((ytr - m0) / s0).astype("float32")

    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr_s)),
        batch_size=BATCH, shuffle=True,  # shuffling windows is fine, the split is already by time
    )

    model = LSTMForecaster(n_features=Xtr.shape[-1], out_len=OUT_LEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.L1Loss()  # optimizes MAE directly

    best_val, bad, best_state = float("inf"), 0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)

        val_mae = np.abs(predict(model, Xva_s, m0, s0) - yva).mean()
        print(f"epoch {epoch:2} | train loss {total / len(loader.dataset):.3f} "
              f"| val MAE {val_mae:.2f}")

        if val_mae < best_val:
            best_val, bad = val_mae, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(best_state, ROOT / "models" / "lstm.pt")

    print("\nSplit | Persistence MAE | LSTM MAE")
    for name, Xr, Xs, ys in [("val", Xva, Xva_s, yva), ("test", Xte, Xte_s, yte)]:
        lstm = np.abs(predict(model, Xs, m0, s0) - ys).mean()
        print(f"{name:5} | {persistence_mae(Xr, ys):15.2f} | {lstm:8.2f}")


if __name__ == "__main__":
    main()