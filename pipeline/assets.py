import pandas as pd
import requests
from datetime import datetime
from pathlib import Path
from dagster import asset, AssetExecutionContext

BRONZE_DIR = Path("data/bronze")

CITIES = {
    "Madrid": {"latitude": 40.4168, "longitude": -3.7038},
    "London": {"latitude": 51.5074, "longitude": -0.1278},
    "Paris":  {"latitude": 48.8566, "longitude": 2.3522},
    "Berlin": {"latitude": 52.5200, "longitude": 13.4050},
    "Rome":   {"latitude": 41.9028, "longitude": 12.4964},
}


def fetch_city_weather(city: str, coords: dict) -> dict:
    """
    Fetches current weather for one city from Open-Meteo.
    Returns a flat dict of the fields we care about.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={coords['latitude']}"
        f"&longitude={coords['longitude']}"
        f"&current_weather=true"
    )
    response = requests.get(url, timeout=10)
    response.raise_for_status()

    weather = response.json()["current_weather"]

    return {
        "city":           city,
        "temperature_c":  weather["temperature"],
        "windspeed_kmh":  weather["windspeed"],
        "weathercode":    weather["weathercode"],
        "is_day":         weather["is_day"],
        "fetch_time":     weather["time"],
    }


@asset
def raw_weather(context: AssetExecutionContext) -> pd.DataFrame:
    """
    Fetches current weather for all cities and writes raw data
    to a timestamped Parquet file in the bronze layer.
    """
    context.log.info("Starting weather ingestion for all cities")

    records = []
    for city, coords in CITIES.items():
        record = fetch_city_weather(city, coords)
        records.append(record)
        context.log.info(f"Fetched: {city} — {record['temperature_c']}°C")

    df = pd.DataFrame(records)

    # Write to bronze layer with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = BRONZE_DIR / f"weather_{timestamp}.parquet"
    df.to_parquet(output_path, index=False)

    context.log.info(f"Bronze file written: {output_path}")
    context.log.info(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    return df