from dagster import Definitions, define_asset_job, ScheduleDefinition
from pipeline.assets import raw_weather, silver_weather, quality_gate, gold_weather

# Define a job that materialises all four pipeline assets in order.
pipeline_job = define_asset_job(
    name="full_pipeline_job",
    selection=[raw_weather, silver_weather, quality_gate, gold_weather],
)

# Hourly schedule.
hourly_schedule = ScheduleDefinition(
    name="hourly_pipeline_schedule",
    job=pipeline_job,
    cron_schedule="0 * * * *",  # every hour on the hour
)

defs = Definitions(
    assets    = [raw_weather, silver_weather, quality_gate, gold_weather],
    jobs      = [pipeline_job],
    schedules = [hourly_schedule],
)