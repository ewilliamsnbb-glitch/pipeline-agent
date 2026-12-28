from pydantic import BaseModel


class ColumnProfile(BaseModel):
    """Structured metadata about one column of a DataFrame."""

    name: str
    dtype: str
    non_null_count: int
    null_count: int
    null_pct: float
    n_unique: int


class SchemaProfile(BaseModel):
    """Structured metadata about a whole DataFrame's schema."""

    n_rows: int
    n_columns: int
    columns: list[ColumnProfile]


class NumericColumnSummary(BaseModel):
    """Summary statistics for a single numeric column."""

    name: str
    count: int
    mean: float
    median: float
    std: float
    min: float
    q1: float
    q3: float
    max: float
    skew: float


class NumericSummary(BaseModel):
    """Summary statistics for all numeric columns of a DataFrame."""

    columns: list[NumericColumnSummary]


class ValueCount(BaseModel):
    """A single value and how often it appears."""

    value: str
    count: int
    pct: float


class CategoricalColumnSummary(BaseModel):
    """Summary statistics for a single non-numeric column."""

    name: str
    count: int
    n_unique: int
    mode: str
    mode_count: int
    mode_pct: float
    top_values: list[ValueCount]
    entropy: float


class CategoricalSummary(BaseModel):
    """Summary statistics for all non-numeric columns of a DataFrame."""

    columns: list[CategoricalColumnSummary]    


class Outlier(BaseModel):
    """A single outlier value found in a column."""

    row_index: int
    value: float
    side: str  # "low" or "high"


class OutlierColumnReport(BaseModel):
    """Outliers detected in a single numeric column."""

    name: str
    lower_bound: float
    upper_bound: float
    outliers: list[Outlier]
    outlier_count: int
    outlier_pct: float


class OutlierReport(BaseModel):
    """Outlier detection results across all numeric columns."""

    columns: list[OutlierColumnReport]


class ColumnCorrelation(BaseModel):
    """Correlation between a pair of numeric columns."""

    col_a: str
    col_b: str
    pearson: float
    spearman: float
    abs_pearson: float  # for sorting by strength


class CorrelationReport(BaseModel):
    """Pairwise correlations between all numeric columns."""

    pairs: list[ColumnCorrelation]


class ColumnMissingness(BaseModel):
    """Null statistics for a single column."""

    name: str
    null_count: int
    null_pct: float


class ColumnPairMissingness(BaseModel):
    """Co-occurrence of nulls between two columns."""

    col_a: str
    col_b: str
    both_null_count: int
    both_null_pct: float
    null_correlation: float  # Pearson correlation of null-indicator vectors


class MissingnessReport(BaseModel):
    """Full missingness analysis for a DataFrame."""

    total_rows: int
    columns_with_nulls: list[ColumnMissingness]
    pair_correlations: list[ColumnPairMissingness]


class DatasetAnalysis(BaseModel):
    """Complete EDA output for a single DataFrame."""

    dataset_name: str
    analysed_at: str  # ISO 8601 timestamp
    n_rows: int
    n_columns: int
    schema_profile: SchemaProfile
    numeric_summary: NumericSummary
    categorical_summary: CategoricalSummary
    outlier_report: OutlierReport
    correlation_report: CorrelationReport
    missingness_report: MissingnessReport  


class Insight(BaseModel):
    """A single finding produced by the EDA agent."""

    finding: str
    severity: str  # "high", "medium", or "low"
    columns_involved: list[str]
    recommended_action: str


class DiagnosisEvidence(BaseModel):
    """A single piece of supporting evidence for an anomaly diagnosis."""

    observation: str
    value: str  # the specific number or fact being cited


class Diagnosis(BaseModel):
    """The agent's diagnosis of why a specific data point is anomalous."""

    column: str
    row_index: int
    value: float
    explanation: str
    likely_cause: str  # "data_error", "genuine_extreme", "insufficient_context"
    supporting_evidence: list[DiagnosisEvidence]
    confidence: str  # "high", "medium", "low"