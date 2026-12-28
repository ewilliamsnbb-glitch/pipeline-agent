import json
from dataclasses import dataclass
from datetime import datetime
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from dagster import AssetExecutionContext, asset
from dotenv import load_dotenv

from backend.pipeline.datasets import ACTIVE_DATASET
from backend.analysis.analyse import run_analysis
from backend.agent import run_agent, diagnose_anomaly

load_dotenv()

# The active dataset drives everything dataset-specific. Swap it with the
# PIPELINE_DATASET env var (see backend/pipeline/datasets.py).
DS = ACTIVE_DATASET

BRONZE_DIR = Path("data/bronze")
SILVER_DIR = Path("data/silver")
GOLD_DIR = Path("data/gold")
DEAD_LETTER_DIR = Path("data/dead_letter")
INCIDENTS_DIR = Path("data/incidents")
REPORTS_DIR = Path("data/reports")


def _write_artifact(directory: Path, prefix: str, data: pl.DataFrame | str) -> Path:
    """Publish a complete file without replacing another batch from the same second."""
    directory.mkdir(parents=True, exist_ok=True)
    extension = ".parquet" if isinstance(data, pl.DataFrame) else ".json"
    with TemporaryDirectory(dir=directory) as staging:
        pending = Path(staging) / f"output{extension}"
        if isinstance(data, pl.DataFrame):
            data.write_parquet(pending)
        else:
            pending.write_text(data, encoding="utf-8")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for sequence in count():
            suffix = f"_{sequence:06d}" if sequence else ""
            target = directory / f"{prefix}_{stamp}{suffix}{extension}"
            try:
                # A hard link makes the finished file visible in a single operation.
                # If another writer got this name first, never overwrite its output.
                target.hardlink_to(pending)
            except FileExistsError:
                continue
            return target


@asset
def raw_dataset(context: AssetExecutionContext) -> pl.DataFrame:
    """
    Fetches the active dataset from its source API and writes raw data
    to a timestamped Parquet file in the bronze layer.
    """
    context.log.info(f"Starting ingestion for dataset '{DS.name}'")

    records = DS.fetch()
    df = pl.DataFrame(records)

    output_path = _write_artifact(BRONZE_DIR, DS.name, df)

    context.log.info(f"Bronze file written: {output_path}")
    context.log.info(f"Shape: {df.height} rows × {df.width} columns")

    return df


def _load_latest_bronze() -> tuple[pl.DataFrame, str]:
    """
    Reads the most recently written bronze Parquet file for the active dataset.
    Raises if no bronze files exist.
    """
    files = sorted(BRONZE_DIR.glob(f"{DS.name}_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No bronze files found for '{DS.name}'. Run raw_dataset first."
        )
    return pl.read_parquet(files[-1]), files[-1].name


def _validate_columns(df: pl.DataFrame) -> None:
    """
    Checks that all expected columns are present.
    Raises immediately if any are missing — this is a structural problem.
    """
    missing = set(DS.schema.keys()) - set(df.columns)
    if missing:
        raise ValueError(
            f"Bronze data is missing expected columns: {missing}"
        )


def _cast_types(df: pl.DataFrame) -> pl.DataFrame:
    """
    Explicitly casts each column to its expected type.
    If a cast fails, the error surfaces here — not silently downstream.
    """
    try:
        return df.with_columns(
            [pl.col(col).cast(dtype) for col, dtype in DS.schema.items()]
        )
    except Exception as e:
        raise ValueError(f"Failed to cast columns to expected types: {e}")


def _handle_nulls(df: pl.DataFrame, context: AssetExecutionContext) -> pl.DataFrame:
    """
    Checks for nulls in the dataset's numeric columns.
    Logs a warning for each, fills with column median. This also protects the
    downstream row-level rules, which would otherwise quarantine null values.
    """
    for col in DS.numeric_columns:
        null_count = df[col].null_count()
        if null_count > 0:
            median_val = df[col].median()
            context.log.warning(
                f"Column '{col}' has {null_count} null(s) — filling with median ({median_val})"
            )
            df = df.with_columns(pl.col(col).fill_null(median_val))
    return df


@asset(deps=[raw_dataset])
def silver_dataset(context: AssetExecutionContext) -> pl.DataFrame:
    """
    Reads the latest bronze file, validates structure, casts types,
    handles nulls, and writes a clean Parquet file to the silver layer.
    """
    context.log.info("Starting silver transformation")

    # Load
    df, source_filename = _load_latest_bronze()
    context.log.info(f"Loaded bronze file: {source_filename} — {df.height} rows")

    # Validate structure
    _validate_columns(df)
    context.log.info("Column structure validated")

    # Cast types
    df = _cast_types(df)
    context.log.info("Types cast successfully")

    # Handle nulls
    df = _handle_nulls(df, context)

    # Add a provenance column — where did this silver row come from?
    df = df.with_columns(pl.lit(source_filename).alias("source_file"))

    # Write to silver layer
    output_path = _write_artifact(SILVER_DIR, DS.name, df)

    context.log.info(f"Silver file written: {output_path}")
    context.log.info(f"Final shape: {df.height} rows × {df.width} columns")

    return df


def _diagnose_quarantined_rows(
    full_df: pl.DataFrame,
    full_analysis,
    quarantine_df: pl.DataFrame,
    context: AssetExecutionContext,
) -> list[dict]:
    """
    Calls diagnose_anomaly() for each quarantined row's failing column.
    Returns a list of dicts ready for serialisation into the incident report.
    """
    context.log.info(
        f"Diagnosing {quarantine_df.height} quarantined row(s) with LLM"
    )

    diagnoses = []

    for row in quarantine_df.iter_rows(named=True):
        row_id = row["_row_id"]
        reason = row["_quarantine_reason"]
        # The reason looks like "temperature_c=450.0 fails validation"
        # Extract the column name (everything before the first '=')
        col_name = reason.split("=")[0].strip()

        if col_name not in full_df.columns:
            context.log.warning(
                f"Could not identify column for diagnosis: {reason}"
            )
            continue

        try:
            diagnosis = diagnose_anomaly(
                df=full_df,
                analysis=full_analysis,
                column_name=col_name,
                row_index=row_id,
            )
            entity = row.get(DS.entity_column, "unknown")
            diagnoses.append({
                "row_index":         int(row_id),
                "entity":            entity,
                "entity_column":     DS.entity_column,
                "column":            col_name,
                "value":             row[col_name],
                "quarantine_reason": reason,
                "diagnosis":         diagnosis.model_dump(),
            })
            context.log.warning(
                f"  Diagnosis [{diagnosis.likely_cause}] for {entity}: {diagnosis.explanation[:120]}..."
            )
        except Exception as e:
            context.log.error(
                f"Diagnosis failed for row {row_id}: {e}"
            )

    return diagnoses


def _write_incident_report(
    analysis,
    failures: list[str],
    quarantine_diagnoses: list[dict],
    context: AssetExecutionContext
) -> None:
    """
    Calls the LLM agent to generate plain-English insights,
    then writes a structured incident report including
    per-row diagnoses for quarantined data.
    """
    context.log.warning("Generating LLM triage report")

    try:
        insights = run_agent(analysis)
    except Exception as e:
        context.log.error(f"LLM triage failed: {e}")
        insights = []

    incident = {
        "dataset":                DS.name,
        "timestamp":              datetime.now().isoformat(),
        "gate_failures":          failures,
        "llm_insights":           [i.model_dump() for i in insights],
        "quarantine_diagnoses":   quarantine_diagnoses,
    }

    incident_path = _write_artifact(INCIDENTS_DIR, "incident", json.dumps(incident, indent=2))

    context.log.warning(f"Incident report written: {incident_path}")

    if insights:
        top = insights[0]
        context.log.warning(
            f"Top insight [{top.severity}]: {top.finding} — {top.recommended_action}"
        )


def _validate_rows(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Applies the active dataset's row-level validation rules.
    Returns (clean_df, quarantine_df). Both retain the '_row_id' column
    added by the caller so a quarantined row can be re-located later.
    Quarantine rows have an extra '_quarantine_reason' column.
    """
    reasons = []

    for row in df.iter_rows(named=True):
        row_reasons = []
        for col, rule in DS.row_rules.items():
            value = row.get(col)
            if value is not None:
                if not rule(value):
                    row_reasons.append(f"{col}={value} fails validation")
            else:
                row_reasons.append(f"{col} is null")
        reasons.append("; ".join(row_reasons) if row_reasons else None)

    df = df.with_columns(pl.Series("_quarantine_reason", reasons, dtype=pl.Utf8))

    quarantine_df = df.filter(pl.col("_quarantine_reason").is_not_null())
    clean_df = df.filter(pl.col("_quarantine_reason").is_null()).drop("_quarantine_reason")

    return clean_df, quarantine_df


def _check_quality(analysis, row_count: int, context: AssetExecutionContext) -> list[str]:
    """
    Applies the active dataset's dataset-level threshold policy to a
    DatasetAnalysis object. Returns a list of failure reasons; empty means pass.

    Outlier policy is expressed as EITHER an absolute count ('max_outlier_count')
    OR a rate ('max_outlier_pct') — the right unit depends on dataset size.
    """
    thresholds = DS.thresholds
    failures = []

    # Row count
    if row_count < thresholds["min_row_count"]:
        failures.append(
            f"Row count too low after quarantine: {row_count} < {thresholds['min_row_count']}"
        )

    # Outliers — absolute count or percentage, whichever the policy specifies
    for col_outlier in analysis.outlier_report.columns:
        if "max_outlier_count" in thresholds and col_outlier.outlier_count > thresholds["max_outlier_count"]:
            failures.append(
                f"Outliers in '{col_outlier.name}': {col_outlier.outlier_count} exceed threshold of {thresholds['max_outlier_count']}"
            )
        if "max_outlier_pct" in thresholds and col_outlier.outlier_pct > thresholds["max_outlier_pct"]:
            failures.append(
                f"Outlier rate in '{col_outlier.name}': {col_outlier.outlier_pct:.1f}% exceeds threshold of {thresholds['max_outlier_pct']:.1f}%"
            )

    # Null rates
    for col_profile in analysis.schema_profile.columns:
        null_rate = col_profile.null_count / row_count if row_count > 0 else 0
        if null_rate > thresholds["max_null_rate"]:
            failures.append(
                f"Null rate in '{col_profile.name}': {null_rate:.1%} exceeds threshold of {thresholds['max_null_rate']:.1%}"
            )

    return failures


@dataclass(frozen=True)
class ApprovedBatch:
    """Only the rows that passed this run's row and dataset checks."""

    run_id: str
    dataset: str
    rows: pl.DataFrame


@asset(deps=[silver_dataset])
def quality_gate(context: AssetExecutionContext) -> ApprovedBatch:
    """
    Validates silver data at row level and dataset level.
    - Bad rows are quarantined to the dead-letter queue.
    - Clean rows are analysed against threshold policy.
    - If thresholds are breached, gold promotion is blocked.
    - A quality report JSON is always written.
    """
    context.log.info("Loading latest silver file")

    files = sorted(SILVER_DIR.glob(f"{DS.name}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No silver files found for '{DS.name}'.")
    latest = files[-1]
    df = pl.read_parquet(latest)
    context.log.info(f"Loaded: {latest.name} — {df.height} rows")

    # Row-level validation. '_row_id' is a stable handle onto each physical
    # row (Polars has no persistent index) so a quarantined row can be
    # re-located inside full_df later for diagnosis.
    df_for_validation = df.drop("source_file", strict=False).with_row_index("_row_id")
    clean_df, quarantine_df = _validate_rows(df_for_validation)

    context.log.info(
        f"Row validation: {clean_df.height} clean, {quarantine_df.height} quarantined"
    )

    # Run EDA analysis on the FULL silver dataset (before quarantine).
    # '_row_id' is dropped here — it's a synthetic handle, not real data,
    # and shouldn't pollute schema/numeric/correlation reports.
    context.log.info("Running EDA analysis on full silver dataset")
    full_analysis = run_analysis(df_for_validation.drop("_row_id"), dataset_name=f"{DS.name}_full")

    # Diagnose each quarantined row using the LLM
    quarantine_diagnoses = []
    if quarantine_df.height > 0:
        quarantine_diagnoses = _diagnose_quarantined_rows(
            df_for_validation, full_analysis, quarantine_df, context
        )

        dl_path = _write_artifact(DEAD_LETTER_DIR, "quarantine", quarantine_df)
        context.log.warning(
            f"Quarantined {quarantine_df.height} row(s) → {dl_path}"
        )
        for row in quarantine_df.iter_rows(named=True):
            context.log.warning(
                f"  {row.get(DS.entity_column, 'unknown')}: {row['_quarantine_reason']}"
            )
    else:
        context.log.info("No rows quarantined")

    # Re-run analysis on clean rows for the quality gate decision
    clean_for_analysis = clean_df.drop("_row_id")
    analysis = run_analysis(clean_for_analysis, dataset_name=DS.name) if clean_df.height > 0 else full_analysis

    # Write quality report
    report_path = _write_artifact(REPORTS_DIR, "quality_report", analysis.model_dump_json(indent=2))
    context.log.info(f"Quality report written: {report_path}")

    # Dataset-level threshold check on clean rows
    failures = _check_quality(analysis, clean_df.height, context)

    if failures:
        failure_summary = "\n".join(f"  - {f}" for f in failures)
        context.log.error(f"Quality gate FAILED:\n{failure_summary}")
        _write_incident_report(analysis, failures, quarantine_diagnoses, context)
        raise ValueError(
            f"Quality gate failed with {len(failures)} issue(s):\n{failure_summary}"
        )

    return ApprovedBatch(context.run.run_id, DS.name, clean_for_analysis)


@asset
def gold_dataset(context: AssetExecutionContext, quality_gate: ApprovedBatch) -> pl.DataFrame:
    """Promote this run's approved rows without reopening the Silver directory."""
    if quality_gate.run_id != context.run.run_id or quality_gate.dataset != DS.name:
        raise ValueError("Gold requires a quality gate approval for this run and dataset.")

    df = quality_gate.rows.with_columns(pl.lit(datetime.now().isoformat()).alias("promoted_at"))

    # Write to gold layer
    output_path = _write_artifact(GOLD_DIR, DS.name, df)

    context.log.info(f"Gold file written: {output_path}")
    context.log.info(f"Promoted {df.height} rows to gold layer")

    return df
