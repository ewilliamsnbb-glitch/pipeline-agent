from datetime import datetime, timezone

import polars as pl

from backend.analysis.eda import (
    categorical_summary,
    correlation_report,
    detect_outliers,
    missingness_report,
    numeric_summary,
    profile_schema,
)
from backend.analysis.models import DatasetAnalysis


def run_analysis(df: pl.DataFrame, dataset_name: str = "dataset") -> DatasetAnalysis:
    """
    Run all EDA primitives on a DataFrame and return a single
    DatasetAnalysis object containing the complete picture.

    Parameters
    ----------
    df : pl.DataFrame
        The DataFrame to analyse.
    dataset_name : str
        A human-readable name for the dataset, used in agent prompts
        and report headers. Defaults to 'dataset'.

    Returns
    -------
    DatasetAnalysis
        All six primitive results assembled into one typed object,
        ready to serialise and pass to the agent layer.
    """
    return DatasetAnalysis(
        dataset_name=dataset_name,
        analysed_at=datetime.now(timezone.utc).isoformat(),
        n_rows=len(df),
        n_columns=len(df.columns),
        schema_profile=profile_schema(df),
        numeric_summary=numeric_summary(df),
        categorical_summary=categorical_summary(df),
        outlier_report=detect_outliers(df),
        correlation_report=correlation_report(df),
        missingness_report=missingness_report(df),
    )
