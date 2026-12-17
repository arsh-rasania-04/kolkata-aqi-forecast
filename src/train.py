import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from features import build_dataset, clean_and_featurize
from dataset import make_windows, split_by_time, fit_scaler, apply_scaler, OUT_LEN
from model import LSTMForecaster

ROOT = Path(__file__).resolve().parent.parent
SPLITS = {
    "tune": ("2024-09-01", "2025-01-01"),   # train: 2022 to Aug 2024, val: Sep-Dec 2024
    "final": ("2025-09-01", "2025-09-01"),  # train: everything before Sep 2025, test: Sep 2025 onward
}
TRAIN_END, VAL_END = SPLITS["final"]        # baselines.py imports these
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "final"], default="tune")
    ap.add_argument("--epochs", type=int, default=None,
                    help="fixed epoch count for final mode (best epoch from tune)")
    args = ap.parse_args()
    tuning = args.mode == "tune"
    if not tuning and args.epochs is None:
        raise SystemExit("final mode needs --epochs N (the best epoch from tune mode)")

    torch.manual_seed(42)
    np.random.seed(42)

    train_end, val_end = SPLITS[args.mode]
    df = clean_and_featurize(build_dataset())
    X, y, t = make_windows(df)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_time(X, y, t, train_end, val_end)

    mean, std = fit_scaler(Xtr)
    m0, s0 = mean[0], std[0]  # aqi_clean is feature 0 and also the target
    scale = lambda a: apply_scaler(a, mean, std).astype("float32")

    Xtr_s = scale(Xtr)
    ytr_s = ((ytr - m0) / s0).astype("float32")
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr_s)),
        batch_size=BATCH, shuffle=True,
    )

    model = LSTMForecaster(n_features=Xtr.shape[-1], out_len=OUT_LEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.L1Loss()

    max_epochs = EPOCHS if tuning else args.epochs
    best_val, best_epoch, bad, best_state = float("inf"), 0, 0, None
    Xva_s = scale(Xva) if tuning else None

    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        msg = f"epoch {epoch:2} | train loss {total / len(loader.dataset):.3f}"

        if tuning:
            val_mae = np.abs(predict(model, Xva_s, m0, s0) - yva).mean()
            print(msg + f" | val MAE {val_mae:.2f}")
            if val_mae < best_val:
                best_val, best_epoch, bad = val_mae, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    print("early stopping")
                    break
        else:
            print(msg)

    (ROOT / "models").mkdir(exist_ok=True)
    if tuning:
        model.load_state_dict(best_state)
        torch.save(best_state, ROOT / "models" / "lstm_tune.pt")
        print(f"\nBest epoch: {best_epoch}  (final run: --mode final --epochs {best_epoch})")
        evals = [("val", Xva, yva)]
    else:
        torch.save(model.state_dict(), ROOT / "models" / "lstm.pt")
        evals = [("test", Xte, yte)]

    print("\nSplit | Persistence MAE | LSTM MAE")
    for name, Xr, ys in evals:
        lstm = np.abs(predict(model, scale(Xr), m0, s0) - ys).mean()
        print(f"{name:5} | {persistence_mae(Xr, ys):15.2f} | {lstm:8.2f}")


if __name__ == "__main__":
    main()