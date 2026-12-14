"""The only place where totals are computed.

KPIs, charts, the assistant and exports all call these functions, so the same
question can never give two different answers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pybi.core import parsing
from pybi.core.profiling import DATETIME, NUMERIC, schema, semantic_type
from pybi.errors import PyBIError

COUNT_ROWS = "count rows"
# Aggregation -> column types it accepts. None means any type.
AGGREGATIONS: dict[str, set[str] | None] = {
    COUNT_ROWS: None,
    "count values": None,
    "distinct count": None,
    "sum": {NUMERIC},
    "mean": {NUMERIC},
    "median": {NUMERIC},
    "min": {NUMERIC, DATETIME},
    "max": {NUMERIC, DATETIME},
    "std dev": {NUMERIC},
}
MISSING_LABEL = "(missing)"
DATE_GRAINS = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q", "year": "Y"}


def allowed_aggregations(kind: str | None) -> list[str]:
    """Aggregations that make sense for a column type (None = no column chosen)."""
    if kind is None:
        return [COUNT_ROWS]
    return [a for a, types in AGGREGATIONS.items() if a != COUNT_ROWS and (types is None or kind in types)]


def check(aggregation: str, column: str | None, columns: dict[str, str]) -> None:
    if aggregation not in AGGREGATIONS:
        raise PyBIError(f"Unknown calculation '{aggregation}'.")
    if aggregation == COUNT_ROWS:
        return
    if column is None:
        raise PyBIError(f"Choose a column for '{aggregation}'.")
    if column not in columns:
        raise PyBIError(f"Column '{column}' does not exist in this dataset.")
    types = AGGREGATIONS[aggregation]
    if types is not None and columns[column] not in types:
        raise PyBIError(f"'{aggregation}' does not work on '{column}' because it is {columns[column]}.")


def _reduce(series: pd.Series, aggregation: str):
    """Reduce values or groups. Missing values are ignored, never counted as zero."""
    if aggregation == "count values":
        return series.count()
    if aggregation == "distinct count":
        return series.nunique()
    if aggregation == "sum":
        return series.sum(min_count=1)  # nothing to add gives missing, not 0
    if aggregation == "std dev":
        return series.std(ddof=1)
    return getattr(series, aggregation)()  # mean, median, min, max


def compute(df: pd.DataFrame, aggregation: str, column: str | None = None):
    """One number (or date) for the whole table. NaN/NaT when it is undefined."""
    check(aggregation, column, schema(df))
    if aggregation == COUNT_ROWS:
        return len(df)
    return _reduce(df[column], aggregation)


def group_key(series: pd.Series, grain: str | None = None) -> pd.Series:
    """Prepare a column for grouping. Missing becomes a visible group."""
    if semantic_type(series) == DATETIME and grain:
        if grain not in DATE_GRAINS:
            raise PyBIError(f"Unknown date grouping '{grain}'.")
        return series.dt.to_period(DATE_GRAINS[grain]).dt.start_time
    if semantic_type(series) in (DATETIME, NUMERIC):
        return series
    return parsing.as_text(series).fillna(MISSING_LABEL)


def aggregate(df: pd.DataFrame, by: list[str], aggregation: str, column: str | None = None,
              grains: dict[str, str] | None = None) -> pd.DataFrame:
    """Group by one or more columns. The last column of the result holds the values."""
    columns = schema(df)
    check(aggregation, column, columns)
    if not by:
        raise PyBIError("Choose a column to group by.")
    for name in by:
        if name not in columns:
            raise PyBIError(f"Column '{name}' does not exist in this dataset.")
    grains = grains or {}
    keys = [group_key(df[name], grains.get(name)).rename(f"key_{i}") for i, name in enumerate(by)]
    if aggregation == COUNT_ROWS:
        values = pd.Series(1, index=df.index).groupby(keys, dropna=False, sort=True).size()
    else:
        values = _reduce(df[column].groupby(keys, dropna=False, sort=True), aggregation)
    result = values.rename("result").reset_index()
    result.columns = [*by, measure_label(aggregation, column)]
    return result


def measure_label(aggregation: str, column: str | None) -> str:
    return "Number of rows" if aggregation == COUNT_ROWS else f"{aggregation} of {column}"


# ------------------------------------------------------------------------ KPIs
@dataclass(frozen=True)
class KPI:
    label: str
    aggregation: str
    column: str | None = None
    decimals: int = 2
    unit: str = ""


def kpi_problem(kpi: KPI, columns: dict[str, str]) -> str | None:
    try:
        check(kpi.aggregation, kpi.column, columns)
    except PyBIError as exc:
        return f"KPI '{kpi.label}': {exc}"
    return None


def format_value(value, decimals: int = 2, unit: str = "") -> str:
    """Full numbers with separators. Nothing is shortened to '1.2M'."""
    if value is None or pd.isna(value):
        return "n/a"
    if isinstance(value, pd.Timestamp):
        return parsing.label_text(value)
    if isinstance(value, (int, np.integer)):
        text = f"{int(value):,}"
    else:
        text = f"{float(value):,.{decimals}f}"
    return f"{text} {unit}".strip()


def kpi_from_dict(data: dict) -> KPI:
    try:
        return KPI(
            str(data["label"]), str(data["aggregation"]), data.get("column"),
            int(data.get("decimals", 2)), str(data.get("unit", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PyBIError(f"Invalid KPI: {exc}") from exc
