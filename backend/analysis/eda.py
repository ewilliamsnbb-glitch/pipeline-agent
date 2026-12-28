import polars as pl
import polars.selectors as cs
import numpy as np
import math

from itertools import combinations

from backend.analysis.models import (
    CategoricalColumnSummary,
    CategoricalSummary,
    ColumnCorrelation,
    ColumnMissingness,
    ColumnPairMissingness,
    ColumnProfile,
    CorrelationReport,
    MissingnessReport,
    NumericColumnSummary,
    NumericSummary,
    Outlier,
    OutlierColumnReport,
    OutlierReport,
    SchemaProfile,
    ValueCount,
)

def profile_schema(df: pl.DataFrame) -> SchemaProfile:
    """
    Return structured metadata describing a DataFrame's schema.

    For each column: name, dtype, non-null count, null count, null
    percentage, and number of unique values. Plus overall row and
    column counts.
    """
    n_rows = df.height
    columns: list[ColumnProfile] = []

    for col_name in df.columns:
        series = df[col_name]
        null_count = series.null_count()
        non_null_count = n_rows - null_count
        null_pct = round(100 * null_count / n_rows, 2) if n_rows > 0 else 0.0

        columns.append(
            ColumnProfile(
                name=str(col_name),
                dtype=str(series.dtype),
                non_null_count=non_null_count,
                null_count=null_count,
                null_pct=null_pct,
                n_unique=series.drop_nulls().n_unique(),
            )
        )

    return SchemaProfile(
        n_rows=n_rows,
        n_columns=len(df.columns),
        columns=columns,
    )

def numeric_summary(df: pl.DataFrame) -> NumericSummary:
    """
    Compute summary statistics for each numeric column in the DataFrame.

    For each numeric column: count of non-null values, mean, median,
    standard deviation, min, max, 25th and 75th percentiles, and skew.
    Non-numeric columns are silently skipped. Columns with zero
    non-null values are also skipped (no meaningful statistics).
    """
    numeric_df = df.select(cs.numeric())

    columns: list[NumericColumnSummary] = []
    for col_name in numeric_df.columns:
        non_null = numeric_df[col_name].drop_nulls()

        if len(non_null) == 0:
            continue  # nothing to summarise

        columns.append(
            NumericColumnSummary(
                name=str(col_name),
                count=len(non_null),
                mean=float(non_null.mean()),
                median=float(non_null.median()),
                std=float(non_null.std()) if len(non_null) >= 2 else float("nan"),
                min=float(non_null.min()),
                q1=float(non_null.quantile(0.25)),
                q3=float(non_null.quantile(0.75)),
                max=float(non_null.max()),
                # bias=False matches pandas' default (bias-corrected sample skew)
                skew=float(non_null.skew(bias=False)) if len(non_null) >= 3 else float("nan"),
            )
        )

    return NumericSummary(columns=columns)


def categorical_summary(df: pl.DataFrame, top_n: int = 5) -> CategoricalSummary:
    """
    Compute summary statistics for each non-numeric column in the DataFrame.

    For each column: count of non-null values, number of unique values,
    mode (most common value) and its share, top N most common values
    with their counts and percentages, and Shannon entropy in bits.
    Numeric columns are silently skipped.
    """
    cat_df = df.select(~cs.numeric())

    columns: list[CategoricalColumnSummary] = []
    for col_name in cat_df.columns:
        non_null = cat_df[col_name].drop_nulls()
        total = len(non_null)

        if total == 0:
            continue  # nothing to summarise

        counts = non_null.value_counts(sort=True)  # DataFrame of value -> count, sorted descending
        value_col, count_col = counts.columns

        # Top N most common values, with counts and percentages
        top_values = [
            ValueCount(
                value=str(value),
                count=int(count),
                pct=round(100 * count / total, 2),
            )
            for value, count in counts.head(top_n).iter_rows()
        ]

        # Mode = the first entry in counts (highest frequency)
        first_value, first_count = counts.row(0)
        mode_value = str(first_value)
        mode_count = int(first_count)
        mode_pct = round(100 * mode_count / total, 2)

        # Shannon entropy in bits: -sum(p_i * log2(p_i))
        probabilities = [count / total for count in counts[count_col]]
        entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)

        columns.append(
            CategoricalColumnSummary(
                name=str(col_name),
                count=total,
                n_unique=non_null.n_unique(),
                mode=mode_value,
                mode_count=mode_count,
                mode_pct=mode_pct,
                top_values=top_values,
                entropy=entropy,
            )
        )

    return CategoricalSummary(columns=columns)


def detect_outliers(df: pl.DataFrame, iqr_factor: float = 1.5) -> OutlierReport:
    """
    Detect outliers in numeric columns using the IQR (Tukey) rule.

    For each numeric column, computes Q1 - factor*IQR and Q3 + factor*IQR
    as the lower and upper bounds. Any value outside these bounds is
    flagged as an outlier. Default factor is 1.5 (Tukey's classical fence);
    3.0 is sometimes used for "far outliers" only.

    Columns with fewer than 4 non-null values are skipped — quartiles
    aren't meaningful on tiny samples.

    row_index reflects each column's own position among its non-null
    values (Polars has no persistent row index) — it's descriptive only,
    used for LLM narrative context, never used to re-look-up a row.
    """
    numeric_df = df.select(cs.numeric())

    columns: list[OutlierColumnReport] = []
    for col_name in numeric_df.columns:
        series = numeric_df[col_name]
        non_null_df = series.drop_nulls().to_frame().with_row_index("_pos")

        if non_null_df.height < 4:
            continue

        q1 = float(non_null_df[col_name].quantile(0.25))
        q3 = float(non_null_df[col_name].quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - iqr_factor * iqr
        upper_bound = q3 + iqr_factor * iqr

        low_rows = non_null_df.filter(pl.col(col_name) < lower_bound)
        high_rows = non_null_df.filter(pl.col(col_name) > upper_bound)

        outliers: list[Outlier] = []
        for pos, value in low_rows.iter_rows():
            outliers.append(Outlier(row_index=int(pos), value=float(value), side="low"))
        for pos, value in high_rows.iter_rows():
            outliers.append(Outlier(row_index=int(pos), value=float(value), side="high"))

        columns.append(
            OutlierColumnReport(
                name=str(col_name),
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                outliers=outliers,
                outlier_count=len(outliers),
                outlier_pct=round(100 * len(outliers) / non_null_df.height, 2),
            )
        )

    return OutlierReport(columns=columns)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def correlation_report(df: pl.DataFrame, min_rows: int = 5) -> CorrelationReport:
    """
    Compute Pearson and Spearman correlations for all pairs of numeric columns.

    Pairs are returned sorted by absolute Pearson correlation descending,
    so the strongest relationships appear first. Pairs involving columns
    with insufficient non-null overlap (fewer than min_rows) are skipped.
    """
    numeric_df = df.select(cs.numeric())
    col_names = list(numeric_df.columns)

    pairs: list[ColumnCorrelation] = []
    for col_a, col_b in combinations(col_names, 2):
        # Pairwise-drop nulls, same semantics as pandas' pairwise .corr()
        overlap = numeric_df.select([col_a, col_b]).drop_nulls()
        if overlap.height < min_rows:
            continue

        a = overlap[col_a].to_numpy()
        b = overlap[col_b].to_numpy()

        # Zero-variance columns make correlation undefined (matches pandas NaN-skip)
        if np.std(a) == 0 or np.std(b) == 0:
            continue

        pearson = _pearson(a, b)
        rank_a = overlap[col_a].rank().to_numpy()
        rank_b = overlap[col_b].rank().to_numpy()
        spearman = _pearson(rank_a, rank_b)

        if not (pearson == pearson and spearman == spearman):  # NaN check
            continue

        pairs.append(
            ColumnCorrelation(
                col_a=str(col_a),
                col_b=str(col_b),
                pearson=round(pearson, 4),
                spearman=round(spearman, 4),
                abs_pearson=round(abs(pearson), 4),
            )
        )

    pairs.sort(key=lambda p: p.abs_pearson, reverse=True)
    return CorrelationReport(pairs=pairs)


def missingness_report(df: pl.DataFrame) -> MissingnessReport:
    """
    Analyse null patterns across the DataFrame.

    Returns per-column null counts for columns that have any nulls,
    plus pairwise null co-occurrence statistics for every pair of
    columns that both have at least one null. The null_correlation
    field is the Pearson correlation between the two columns'
    null-indicator vectors (1 where null, 0 where not null) — a
    high value means the two columns tend to be missing together.
    """
    total_rows = df.height

    null_counts = {col: df[col].null_count() for col in df.columns}
    columns_with_nulls = [
        ColumnMissingness(
            name=str(col),
            null_count=null_counts[col],
            null_pct=round(100 * null_counts[col] / total_rows, 2),
        )
        for col in df.columns
        if null_counts[col] > 0
    ]

    # Pairwise null co-occurrence for columns that both have nulls
    null_col_names = [c.name for c in columns_with_nulls]
    pair_correlations: list[ColumnPairMissingness] = []

    for col_a, col_b in combinations(null_col_names, 2):
        indicator_a = df[col_a].is_null().cast(pl.Int8).to_numpy()
        indicator_b = df[col_b].is_null().cast(pl.Int8).to_numpy()

        both_null = int(((indicator_a == 1) & (indicator_b == 1)).sum())
        both_null_pct = round(100 * both_null / total_rows, 2)

        # If either column is all-null or all-non-null, std=0 -> correlation undefined
        if np.std(indicator_a) == 0 or np.std(indicator_b) == 0:
            null_corr = 0.0
        else:
            null_corr = round(_pearson(indicator_a, indicator_b), 4)

        pair_correlations.append(
            ColumnPairMissingness(
                col_a=str(col_a),
                col_b=str(col_b),
                both_null_count=both_null,
                both_null_pct=both_null_pct,
                null_correlation=null_corr,
            )
        )

    # Sort by null_correlation descending — strongest co-occurrence first
    pair_correlations.sort(key=lambda p: p.null_correlation, reverse=True)

    return MissingnessReport(
        total_rows=total_rows,
        columns_with_nulls=columns_with_nulls,
        pair_correlations=pair_correlations,
    )
