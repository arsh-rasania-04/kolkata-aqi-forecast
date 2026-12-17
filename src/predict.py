from pathlib import Path
import numpy as np
import pandas as pd
import torch

from dataset import FEATURES, IN_LEN, OUT_LEN
from model import LSTMForecaster

ROOT = Path(__file__).resolve().parent.parent
# first as_of whose forecast hours were never seen in training (train ended 2025-09-01)
MIN_AS_OF = pd.Timestamp("2025-08-31 23:00")


def category(aqi):
    """CPCB AQI categories."""
    for limit, name in [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
                        (300, "Poor"), (400, "Very Poor")]:
        if aqi <= limit:
            return name
    return "Severe"


class Forecaster:
    def __init__(self):
        sc = np.load(ROOT / "artifacts" / "scaler.npz")
        self.mean, self.std = sc["mean"], sc["std"]
        assert len(self.mean) == len(FEATURES), "scaler and FEATURES are out of sync"

        self.models = []
        for p in sorted((ROOT / "artifacts").glob("final_seed*.pt")):
            m = LSTMForecaster(n_features=len(FEATURES), out_len=OUT_LEN)
            m.load_state_dict(torch.load(p, map_location="cpu"))
            m.eval()
            self.models.append(m)
        if not self.models:
            raise FileNotFoundError("no model files in artifacts/")

        self.df = pd.read_csv(ROOT / "deploy_data" / "replay.csv",
                              parse_dates=["time"], index_col="time")
        self.max_as_of = self.df.index.max()
                # an as_of is valid only if all 168 input hours have every feature present
        ok = self.df[FEATURES].notna().all(axis=1)
        full = ok.rolling(IN_LEN).sum() == IN_LEN
        self.valid = full[full & (full.index >= MIN_AS_OF)].index
        if len(self.valid) == 0:
            raise RuntimeError("no valid as_of times in replay data")
        self.default_as_of = self.valid.max()  # latest time we can actually forecast from

    def forecast(self, as_of=None):
        as_of = self.default_as_of if as_of is None else pd.Timestamp(as_of).floor("h")
        if not (MIN_AS_OF <= as_of <= self.max_as_of):
            raise ValueError(f"as_of must be between {MIN_AS_OF} and {self.max_as_of}")

        # the window ends at as_of (last observed hour); forecasts start at as_of + 1h
        start = as_of - pd.Timedelta(hours=IN_LEN - 1)
        win = self.df.loc[start:as_of, FEATURES]
        if len(win) != IN_LEN or win.isna().any().any():
            raise ValueError(
                "input window has missing data (long sensor gap); "
                "see /valid_times for usable as_of values"
            )

        x = ((win.to_numpy("float32") - self.mean) / self.std).astype("float32")[None]
        with torch.no_grad():
            preds = [m(torch.from_numpy(x)).numpy() for m in self.models]
        pred = np.mean(preds, axis=0)[0] * self.std[0] + self.mean[0]
        pred = np.clip(pred, 0, 500)

        idx = pd.date_range(as_of + pd.Timedelta(hours=1), periods=OUT_LEN, freq="h")
        actual = self.df["aqi_clean"].reindex(idx)
        last = float(win["aqi_clean"].iloc[-1])

        return {
            "as_of": as_of.isoformat(),
            "last_observed_aqi": round(last, 1),
            "forecast": [
                {
                    "time": t.isoformat(),
                    "forecast": round(float(p), 1),
                    "category": category(p),
                    "persistence": round(last, 1),
                    "actual": None if pd.isna(a) else round(float(a), 1),
                }
                for t, p, a in zip(idx, pred, actual)
            ],
        }