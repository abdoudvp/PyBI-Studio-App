"""Describe a dataset: column types, statistics, quality warnings and health score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pybi.core import parsing

NUMERIC, CATEGORICAL, BOOLEAN, DATETIME = "numeric", "categorical", "boolean", "datetime"
TYPES = (NUMERIC, CATEGORICAL, BOOLEAN, DATETIME)
HEALTH_FORMULA = "50% completeness + 25% uniqueness + 25% consistency"


def semantic_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series.dtype):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return DATETIME
    if pd.api.types.is_numeric_dtype(series.dtype):
        return NUMERIC
    return CATEGORICAL


def schema(df: pd.DataFrame) -> dict[str, str]:
    """Column name -> type. Everything that validates a selection uses this."""
    return {c: semantic_type(df[c]) for c in df.columns}


def columns_of(df: pd.DataFrame, *types: str) -> list[str]:
    return [c for c, t in schema(df).items() if t in types]


# ------------------------------------------------------------------ statistics
def overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missing values and cardinality."""
    rows = []
    for name, kind in schema(df).items():
        counts = df[name].value_counts()  # ignores missing values
        rows.append({
            "Column": name,
            "Type": kind,
            "Missing": int(df[name].isna().sum()),
            "Missing %": 100 * float(df[name].isna().mean()) if len(df) else 0.0,
            "Distinct": len(counts),
            "Most frequent": parsing.label_text(counts.index[0]) if len(counts) else "",
            "Its count": int(counts.iloc[0]) if len(counts) else 0,
        })
    return pd.DataFrame(rows)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Statistics ignore missing values. Standard deviation is the sample one (n-1)."""
    rows = []
    for name in columns_of(df, NUMERIC):
        s = df[name].dropna()
        rows.append({
            "Column": name, "Count": len(s), "Mean": s.mean(), "Std dev": s.std(ddof=1), "Min": s.min(),
            "25%": s.quantile(0.25), "Median": s.median(), "75%": s.quantile(0.75), "Max": s.max(),
            "Skewness": s.skew() if len(s) > 2 else np.nan, "Outliers": int(outlier_mask(s).sum()),
        })
    return pd.DataFrame(rows)


def date_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in columns_of(df, DATETIME):
        s = df[name].dropna()
        rows.append({"Column": name, "Earliest": s.min(), "Latest": s.max(), "Distinct": s.nunique()})
    return pd.DataFrame(rows)


def outlier_limits(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Tukey's rule: more than k interquartile ranges outside the quartiles."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def outlier_mask(series: pd.Series, k: float = 1.5) -> pd.Series:
    low, high = outlier_limits(series, k)
    return (series < low) | (series > high)


# --------------------------------------------------------------------- quality
@dataclass(frozen=True)
class QualityWarning:
    column: str
    message: str
    suggestion: str
    consistency: bool = False  # True when it lowers the health score


def quality_warnings(df: pd.DataFrame) -> list[QualityWarning]:
    found: list[QualityWarning] = []
    repeated = df.duplicated()
    duplicates = int(repeated.sum())
    distinct_rows = df[~repeated]  # a repeated row must not hide an identifier
    if duplicates:
        found.append(QualityWarning("(all)", f"{duplicates:,} exact duplicate row(s)", "Remove them in Data Cleaning"))
    for name, kind in schema(df).items():
        series = df[name]
        present = series.dropna()
        missing = float(series.isna().mean())
        if missing == 1:
            found.append(QualityWarning(name, "Completely empty", "Drop the column", True))
            continue
        if missing >= 0.3:
            found.append(QualityWarning(name, f"{missing:.0%} of values are missing", "Dropping it may be safer than filling it"))
        if present.nunique() == 1 and len(df) > 1:
            found.append(QualityWarning(name, "Holds a single value", "It cannot explain any variation", True))
        if kind == CATEGORICAL:
            found.extend(_text_warnings(name, distinct_rows[name].dropna()))
        elif kind == NUMERIC and _is_row_number(distinct_rows[name]):
            found.append(QualityWarning(name, "Looks like a row identifier", "Do not sum it or use it as a predictor"))
    return found


def _is_row_number(series: pd.Series) -> bool:
    """Whole numbers, all different, and either in order or almost without gaps."""
    if not pd.api.types.is_integer_dtype(series.dtype) or len(series) <= 20 or not series.is_unique:
        return False
    in_order = series.is_monotonic_increasing or series.is_monotonic_decreasing
    return bool(in_order or int(series.max()) - int(series.min()) < 1.1 * len(series))


def _text_warnings(name: str, present: pd.Series) -> list[QualityWarning]:
    found = []
    values = [str(v) for v in present.unique()]
    stripped = {v.strip() for v in values}
    if any(v != v.strip() for v in values):
        found.append(QualityWarning(name, "Some values have extra spaces", "Tidy text: trim spaces", True))
    if len({v.casefold() for v in stripped}) < len(stripped):
        found.append(QualityWarning(name, "Same word with different capitals", "Tidy text: change case", True))
    numeric_like = sum(parsing.number_from_text(parsing.strip_number_decoration(v)) is not None for v in values)
    if numeric_like / len(values) >= 0.8 and not parsing.has_leading_zeros(stripped):
        found.append(QualityWarning(name, "Mostly numbers stored as text", "Convert it to numeric", True))
    elif len(values) == len(present) and len(values) > 20:
        found.append(QualityWarning(name, "Every value is different", "Useful as a label, not for grouping"))
    return found


@dataclass(frozen=True)
class Health:
    score: float
    completeness: float
    uniqueness: float
    consistency: float


def health(df: pd.DataFrame) -> Health:
    """A transparent 0-100 score built from three plain percentages.

    completeness: cells that are filled. uniqueness: rows that are not exact
    duplicates. consistency: columns without a structural problem.
    """
    if df.empty:
        return Health(0.0, 0.0, 0.0, 0.0)
    completeness = 100 * float(df.notna().to_numpy().mean())
    uniqueness = 100 * (1 - float(df.duplicated().mean()))
    flagged = {w.column for w in quality_warnings(df) if w.consistency}
    consistency = 100 * (1 - len(flagged) / df.shape[1])
    score = 0.5 * completeness + 0.25 * uniqueness + 0.25 * consistency
    return Health(score, completeness, uniqueness, consistency)
