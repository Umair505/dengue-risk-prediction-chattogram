"""
Step 2 (optional check): Download daily weather for Chattogram from Open-Meteo.

Why? The Kaggle file already has weather, but we should check it against
an official source and know exactly where it came from.

Run:  python src/02_fetch_weather.py
Output: data/raw/openmeteo_chattogram.csv
"""
import pandas as pd
import requests
import config as C

URL = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": C.LATITUDE,
    "longitude": C.LONGITUDE,
    "start_date": "2022-01-01",
    "end_date": "2025-12-31",
    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean",
    "timezone": "Asia/Dhaka",
}

resp = requests.get(URL, params=params, timeout=60)
resp.raise_for_status()                     # stop with an error if download failed
daily = resp.json()["daily"]

weather = pd.DataFrame(daily).rename(columns={
    "time": "date",
    "temperature_2m_max": "om_tmax",
    "temperature_2m_min": "om_tmin",
    "precipitation_sum": "om_rain",
    "relative_humidity_2m_mean": "om_humidity",
})
out = C.RAW_DIR / "openmeteo_chattogram.csv"
weather.to_csv(out, index=False)
print(f"Saved {len(weather)} days to {out}")
print(weather.head())
