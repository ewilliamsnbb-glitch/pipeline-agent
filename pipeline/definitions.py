from dagster import Definitions
from pipeline.assets import raw_weather

defs = Definitions(
    assets=[raw_weather],
)