"""Filters shared by the dashboard, the report and the assistant."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from pybi.core import parsing
from pybi.core.profiling import BOOLEAN, CATEGORICAL, DATETIME, NUMERIC, schema
from pybi.errors import PyBIError


@dataclass(frozen=True)
class Filter:
    """kind is 'category', 'range' or 'date'. Limits are inclusive.

    Dates are stored as ISO text so that a filter can be written to JSON.
    """

    column: str
    kind: str
    values: tuple[str, ...] = ()
    low: float | str | None = None
    high: float | str | None = None
    include_missing: bool = False

    def describe(self) -> str:
        if self.kind == "category":
            shown = ", ".join(self.values[:5]) + (f" and {len(self.values) - 5} more" if len(self.values) > 5 else "")
            text = f"{self.column} is {shown or '(nothing)'}"
        else:
            text = f"{self.column} from {self.low} to {self.high}"
        return text + (" or missing" if self.include_missing else "")


KIND_FOR_TYPE = {CATEGORICAL: "category", BOOLEAN: "category", NUMERIC: "range", DATETIME: "date"}


def problem(filter_: Filter, columns: dict[str, str]) -> str | None:
    """Explain why a filter cannot be used with these columns, or return None."""
    if filter_.column not in columns:
        return f"Filter on '{filter_.column}': the column does not exist."
    if KIND_FOR_TYPE[columns[filter_.column]] != filter_.kind:
        return f"Filter on '{filter_.column}': the column is now {columns[filter_.column]}."
    return None


def mask(df: pd.DataFrame, filter_: Filter) -> pd.Series:
    issue = problem(filter_, schema(df))
    if issue:
        raise PyBIError(issue)
    series = df[filter_.column]
    if filter_.kind == "category":
        keep = parsing.as_text(series).isin(filter_.values)
    elif filter_.kind == "range":
        keep = series.between(filter_.low, filter_.high)
    else:
        start = pd.Timestamp(filter_.low)
        end = pd.Timestamp(filter_.high) + pd.Timedelta(days=1)  # the last day counts until midnight
        keep = (series >= start) & (series < end)
    keep = keep.fillna(False).astype(bool)
    return keep | series.isna() if filter_.include_missing else keep


def apply(df: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    """Keep the rows that satisfy every filter. The original index is kept."""
    keep = pd.Series(True, index=df.index)
    for f in filters:
        keep &= mask(df, f)
    return df[keep]


def from_dict(data: dict) -> Filter:
    try:
        return Filter(
            str(data["column"]), str(data["kind"]), tuple(str(v) for v in data.get("values", ())),
            data.get("low"), data.get("high"), bool(data.get("include_missing", False)),
        )
    except (KeyError, TypeError) as exc:
        raise PyBIError(f"Invalid filter: {exc}") from exc
