import pandas as pd
import numpy as np
from ingest_aqi import load_all
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

def clean_and_featurize(df, max_gap=6):
    df = df.copy().set_index("time")

    # sirf chhote gaps fill karo; lambe gaps NaN rehne do
    is_na = df["aqi"].isna()
    grp = (is_na != is_na.shift()).cumsum()
    gap_len = is_na.groupby(grp).transform("sum")
    fillable = is_na & (gap_len <= max_gap)
    interp = df["aqi"].interpolate(method="time")
    df["aqi_clean"] = df["aqi"].where(~fillable, interp)

    # circular features
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    df = df.drop(columns=["wind_direction_10m"])
    return df

def build_dataset():
    aqi = load_all()
    weather = pd.read_csv(ROOT / "data" / "raw" / "weather.csv", parse_dates=["time"])

    # abhi ek station; multi-station baad mein
    aqi = aqi[aqi["station"] == "Victoria"].drop(columns="station")

    # poora hourly index banao taaki gaps dikhein, chhupen nahi
    full_idx = pd.date_range(aqi["time"].min(), aqi["time"].max(), freq="h")
    aqi = aqi.set_index("time").reindex(full_idx).rename_axis("time").reset_index()

    df = aqi.merge(weather, on="time", how="left")
    return df

if __name__ == "__main__":
    df = build_dataset()
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "data" / "processed" / "merged.csv", index=False)
    print(df.shape)
    print(df.isna().sum())
    print(df.describe().T[["min", "mean", "max"]])