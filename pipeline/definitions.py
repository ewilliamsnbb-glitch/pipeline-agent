from dagster import Definitions
from pipeline.assets import raw_weather, silver_weather, quality_gate

defs = Definitions(
    assets=[raw_weather, silver_weather, quality_gate],
)