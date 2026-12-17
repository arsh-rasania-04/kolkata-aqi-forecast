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


def ensemble_predict(models, X, mean0, std0):
    return np.mean([predict(m, X, mean0, std0) for m in models], axis=0)


def persistence_mae(X_raw, y):
    pred = np.repeat(X_raw[:, -1:, 0], OUT_LEN, axis=1)
    return np.abs(pred - y).mean()


def train_one(seed, Xtr_s, ytr_s, max_epochs, val=None):
    """Train one LSTM. If val=(Xva_s, yva, m0, s0) is given, use early stopping
    and return the best epoch's weights; otherwise train for exactly max_epochs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr_s)),
        batch_size=BATCH, shuffle=True,
    )
    model = LSTMForecaster(n_features=Xtr_s.shape[-1], out_len=OUT_LEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.L1Loss()

    best_val, best_epoch, bad, best_state = float("inf"), 0, 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if val is not None:
            Xva_s, yva, m0, s0 = val
            val_mae = np.abs(predict(model, Xva_s, m0, s0) - yva).mean()
            if val_mae < best_val:
                best_val, best_epoch, bad = val_mae, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break

    if val is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "final"], default="tune")
    ap.add_argument("--epochs", type=int, default=None,
                    help="fixed epoch count for final mode (median best epoch from tune)")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    tuning = args.mode == "tune"
    if not tuning and args.epochs is None:
        raise SystemExit("final mode needs --epochs N (the median best epoch from tune mode)")

    train_end, val_end = SPLITS[args.mode]
    df = clean_and_featurize(build_dataset())
    X, y, t = make_windows(df)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_time(X, y, t, train_end, val_end)

    mean, std = fit_scaler(Xtr)
    m0, s0 = mean[0], std[0]  # aqi_clean is feature 0 and also the target
    scale = lambda a: apply_scaler(a, mean, std).astype("float32")

    Xtr_s = scale(Xtr)
    ytr_s = ((ytr - m0) / s0).astype("float32")
    Xva_s = scale(Xva) if tuning else None

    models, best_epochs = [], []
    for seed in range(args.seeds):
        if tuning:
            model, be = train_one(seed, Xtr_s, ytr_s, EPOCHS, val=(Xva_s, yva, m0, s0))
            best_epochs.append(be)
            print(f"seed {seed}: best epoch {be}")
        else:
            model, _ = train_one(seed, Xtr_s, ytr_s, args.epochs)
            print(f"seed {seed}: trained {args.epochs} epochs")
        models.append(model)

        # final-mode models are the ones we deploy, so they go to artifacts/ (committed to git)
    out_dir = ROOT / ("artifacts" if args.mode == "final" else "models")
    out_dir.mkdir(exist_ok=True)
    for k, m in enumerate(models):
        torch.save(m.state_dict(), out_dir / f"{args.mode}_seed{k}.pt")
    if args.mode == "final":
        np.savez(out_dir / "scaler.npz", mean=mean, std=std)

    if tuning:
        singles = [np.abs(predict(m, Xva_s, m0, s0) - yva).mean() for m in models]
        ens = np.abs(ensemble_predict(models, Xva_s, m0, s0) - yva).mean()
        print("\nPer-seed val MAE:", [round(float(s), 2) for s in singles])
        print(f"Persistence val MAE: {persistence_mae(Xva, yva):.2f}")
        print(f"Ensemble val MAE:    {ens:.2f}")
        n = int(np.median(best_epochs))
        print(f"\nMedian best epoch: {n}  (final run: --mode final --epochs {n})")
    else:
        ens = np.abs(ensemble_predict(models, scale(Xte), m0, s0) - yte).mean()
        print(f"\nTEST persistence MAE: {persistence_mae(Xte, yte):.2f}")
        print(f"TEST ensemble MAE:    {ens:.2f}")


if __name__ == "__main__":
    main()