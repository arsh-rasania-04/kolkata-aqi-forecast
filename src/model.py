import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """LSTM that predicts a correction on top of the persistence forecast."""

    def __init__(self, n_features, hidden=32, layers=1, out_len=24, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, out_len)
        # start exactly at the persistence forecast; the model only moves away if it helps
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        out, _ = self.lstm(x)
        delta = self.head(out[:, -1])      # last time step summarizes the window
        last_aqi = x[:, -1, 0:1]           # scaled aqi_clean at the last input hour
        return last_aqi + delta            # start from persistence, learn the change