from dagster import Definitions
from pipeline.assets import raw_weather, silver_weather, quality_gate, gold_weather

defs = Definitions(
    assets=[raw_weather, silver_weather, quality_gate, gold_weather],
)