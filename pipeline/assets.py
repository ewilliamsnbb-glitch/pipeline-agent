import pandas as pd
import requests
from dagster import asset

@asset
def raw_weather() -> pd.DataFrame:
    """
    Fetches current weather data for a set of cities from the Open-Meteo API.
    This is the bronze layer entry point — raw data, nothing cleaned yet.
    """
    cities = {
        "Madrid": {"latitude": 40.4168, "longitude": -3.7038},
        "London": {"latitude": 51.5074, "longitude": -0.1278},
        "Paris":  {"latitude": 48.8566, "longitude": 2.3522},
        "Berlin": {"latitude": 52.5200, "longitude": 13.4050},
        "Rome":   {"latitude": 41.9028, "longitude": 12.4964},
    }

    records = []

    for city, coords in cities.items():
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={coords['latitude']}"
            f"&longitude={coords['longitude']}"
            f"&current_weather=true"
        )
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()
        weather = data["current_weather"]

        records.append({
            "city":             city,
            "temperature_c":    weather["temperature"],
            "windspeed_kmh":    weather["windspeed"],
            "weathercode":      weather["weathercode"],
            "is_day":           weather["is_day"],
            "fetch_time":       weather["time"],
        })

    df = pd.DataFrame(records)
    print(df)
    return df