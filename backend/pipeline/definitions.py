from dagster import Definitions, define_asset_job, ScheduleDefinition
from backend.pipeline.assets import raw_dataset, silver_dataset, quality_gate, gold_dataset

pipeline_job = define_asset_job(
    name="full_pipeline_job",
    selection=[raw_dataset, silver_dataset, quality_gate, gold_dataset],
)

hourly_schedule = ScheduleDefinition(
    name="hourly_pipeline_schedule",
    job=pipeline_job,
    cron_schedule="0 * * * *",
)

defs = Definitions(
    assets=[raw_dataset, silver_dataset, quality_gate, gold_dataset],
    jobs=[pipeline_job],
    schedules=[hourly_schedule],
)
