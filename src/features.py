import pandas as pd
from ingest_aqi import load_all
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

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