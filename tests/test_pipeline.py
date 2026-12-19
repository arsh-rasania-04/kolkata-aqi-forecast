import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from dataset import FEATURES, IN_LEN, OUT_LEN, make_windows, split_by_time, fit_scaler
from predict import category, Forecaster


def synthetic_df(n=1000, nan_at=None):
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), index=idx, columns=FEATURES)
    df[FEATURES[0]] = np.arange(n, dtype="float32")  # target = hour position, so splits are checkable
    if nan_at is not None:
        df.iloc[nan_at, 0] = np.nan
    return df


def test_category_boundaries():
    assert category(50) == "Good"
    assert category(51) == "Satisfactory"
    assert category(200) == "Moderate"
    assert category(201) == "Poor"
    assert category(300) == "Poor"
    assert category(301) == "Very Poor"
    assert category(401) == "Severe"


def test_windows_shape_and_nan_dropping():
    clean = make_windows(synthetic_df())
    dirty = make_windows(synthetic_df(nan_at=500))
    X, y, t = dirty
    assert X.shape[1:] == (IN_LEN, len(FEATURES))
    assert y.shape[1] == OUT_LEN
    assert not np.isnan(X).any() and not np.isnan(y).any()
    assert len(X) < len(clean[0])  # windows touching the NaN were dropped


def test_split_has_no_leakage():
    df = synthetic_df()
    X, y, t = make_windows(df)
    train_end, val_end = df.index[600], df.index[800]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_time(X, y, t, train_end, val_end)
    assert len(ytr) and len(yva) and len(yte)
    assert ytr.max() < 600                    # train targets end before train_end
    assert yva[:, 0].min() >= 600 and yva.max() < 800
    assert yte[:, 0].min() >= 800


def test_scaler_shape():
    X, y, t = make_windows(synthetic_df())
    mean, std = fit_scaler(X)
    assert mean.shape == (len(FEATURES),) and (std > 0).all()


@pytest.fixture(scope="module")
def fc():
    return Forecaster()


def test_forecast_output(fc):
    res = fc.forecast()
    assert len(res["forecast"]) == OUT_LEN
    for row in res["forecast"]:
        assert 0 <= row["forecast"] <= 500
        assert row["category"] in {"Good", "Satisfactory", "Moderate",
                                   "Poor", "Very Poor", "Severe"}


def test_invalid_time_is_rejected(fc):
    with pytest.raises(ValueError):
        fc.forecast("2020-01-01T00:00")