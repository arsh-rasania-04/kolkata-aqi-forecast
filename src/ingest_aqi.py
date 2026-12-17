import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PATTERN = re.compile(r"Site_(\d+)_(.+?)_Kolkata.*?_([A-Za-z]+)_(\d{4})_Hourly")

def parse_file(path):
    m = PATTERN.search(path.name)
    site, station, month_name, year = m.groups()
    month = pd.to_datetime(f"{month_name} {year}", format="%B %Y").month

    df = pd.read_excel(path)
    df = df.rename(columns={df.columns[0]: "day"})
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df = df.dropna(subset=["day"])

    long = df.melt(id_vars="day", var_name="hour", value_name="aqi")
    long["hour"] = long["hour"].astype(str).str[:2].astype(int)
    long["time"] = pd.to_datetime(
        {"year": int(year), "month": month,
         "day": long["day"].astype(int), "hour": long["hour"]}
    )
    long["station"] = station
    return long[["time", "station", "aqi"]]

def load_all():
    files = sorted(RAW.glob("AQI_Data_Station_Level_*.xlsx"))
    out = pd.concat([parse_file(f) for f in files]).sort_values(["station", "time"])
    return out.reset_index(drop=True)

if __name__ == "__main__":
    df = load_all()
    df.to_csv(RAW / "aqi_long.csv", index=False)
    print(df.shape)
    print(df.head())
    print("Missing:", df["aqi"].isna().sum(), "/", len(df))