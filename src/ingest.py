import requests
import pandas as pd
from datetime import date, timedelta
from pathlib import Path

LAT, LON = 22.57, 88.36  # Kolkata
START = "2022-01-01"
END = (date.today() - timedelta(days=5)).isoformat()  # archive mein latest kuch din ka data nahi hota

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "precipitation",
]

def fetch_weather():
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": START,
        "end_date": END,
        "hourly": ",".join(HOURLY),
        "timezone": "Asia/Kolkata",
    }
    r = requests.get(URL, params=params, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df

if __name__ == "__main__":
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    df = fetch_weather()
    df.to_csv("data/raw/weather.csv", index=False)
    print(df.shape)
    print(df.head())
    print(df.isna().sum())