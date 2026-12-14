"""Cleaning as a recipe: an ordered list of steps replayed from the original data.

Nothing edits the imported dataset. Removing a step simply replays the others,
so every cleaned table can be explained and reproduced.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from pybi.core import parsing
from pybi.core.profiling import DATETIME, NUMERIC, outlier_limits, semantic_type
from pybi.errors import PyBIError

IMPUTE_STRATEGIES = ("mean", "median", "mode", "constant", "forward fill", "backward fill")
DATE_PARTS = ("year", "quarter", "month", "day", "weekday", "hour")
OPERATORS = ("+", "-", "*", "/")
# Values learned from all rows. Using them before a train/test split would leak.
_LEAKY_STRATEGIES = {"mean", "median", "mode", "backward fill"}


@dataclass(frozen=True)
class Step:
    op: str
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StepResult:
    """What one step did, shown in the history table."""

    description: str
    rows_before: int
    rows_after: int
    missing_before: int
    missing_after: int


def _need(df: pd.DataFrame, columns: list[str]) -> None:
    if not columns:
        raise PyBIError("Choose at least one column.")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise PyBIError(f"Column(s) not found: {', '.join(missing)}.")


def _need_numeric(df: pd.DataFrame, columns: list[str], action: str) -> None:
    _need(df, columns)
    wrong = [c for c in columns if semantic_type(df[c]) != NUMERIC]
    if wrong:
        raise PyBIError(f"{action} needs numeric columns. Not numeric: {', '.join(wrong)}.")


def _need_new_name(df: pd.DataFrame, name: str) -> str:
    name = name.strip()
    if not name:
        raise PyBIError("Give the new column a name.")
    if name in df.columns:
        raise PyBIError(f"A column called '{name}' already exists.")
    return name


# ----------------------------------------------------------------- operations
# Each takes a DataFrame and returns (new DataFrame, sentence for the history).
def drop_missing(df: pd.DataFrame, columns: list[str], how: str = "any"):
    _need(df, columns)
    out = df.dropna(subset=columns, how=how).reset_index(drop=True)
    return out, f"Removed rows with {how} missing value in: {', '.join(columns)}"


def impute(df: pd.DataFrame, columns: list[str], strategy: str, value=None):
    _need(df, columns)
    if strategy not in IMPUTE_STRATEGIES:
        raise PyBIError(f"Unknown filling method '{strategy}'.")
    if strategy in ("mean", "median"):
        _need_numeric(df, columns, f"Filling with the {strategy}")
    out, used = df.copy(), []
    for c in columns:
        series = out[c]
        if strategy == "forward fill":
            out[c] = series.ffill()
        elif strategy == "backward fill":
            out[c] = series.bfill()
        else:
            fill = _typed_constant(series, value) if strategy == "constant" else _statistic(series, strategy)
            out[c] = series.fillna(fill)
            used.append(f"{c} = {_short(fill)}")
    detail = f" ({'; '.join(used)})" if used else " (in the current row order)"
    return out, f"Filled missing values with {strategy} in: {', '.join(columns)}{detail}"


def _short(value) -> str:
    return f"{value:.6g}" if isinstance(value, (float, np.floating)) else parsing.label_text(value)


def _statistic(series: pd.Series, strategy: str):
    present = series.dropna()
    if present.empty:
        raise PyBIError(f"'{series.name}' has no values, so there is no {strategy} to fill with.")
    if strategy == "mode":
        return present.mode().iloc[0]  # ties: the smallest value wins, so it is reproducible
    return getattr(present, strategy)()


def _typed_constant(series: pd.Series, value):
    """Check that the constant has the same type as the column."""
    kind, text = semantic_type(series), str(value if value is not None else "").strip()
    if text == "":
        raise PyBIError("Type the value to fill with.")
    if kind == NUMERIC:
        number = parsing.number_from_text(text)
        if number is None:
            raise PyBIError(f"'{series.name}' is numeric, so the value must be a number such as 12.5.")
        return number
    if kind == DATETIME:
        stamp = parsing.date_from_text(text, "iso")
        if pd.isna(stamp):
            raise PyBIError(f"'{series.name}' is a date, so the value must look like 2026-01-31.")
        return stamp
    if kind == "boolean":
        if text.casefold() not in parsing.TRUE_WORDS | parsing.FALSE_WORDS:
            raise PyBIError(f"'{series.name}' is boolean, so the value must be true or false.")
        return text.casefold() in parsing.TRUE_WORDS
    return text


def drop_duplicates(df: pd.DataFrame, columns: list[str] | None = None, keep: str = "first"):
    if columns:
        _need(df, columns)
    out = df.drop_duplicates(subset=columns or None, keep=keep).reset_index(drop=True)
    return out, f"Removed duplicate rows compared on {', '.join(columns) if columns else 'all columns'}"


def drop_columns(df: pd.DataFrame, columns: list[str]):
    _need(df, columns)
    if len(columns) == df.shape[1]:
        raise PyBIError("At least one column must remain.")
    return df.drop(columns=columns), f"Dropped columns: {', '.join(columns)}"


def rename_column(df: pd.DataFrame, column: str, new_name: str):
    _need(df, [column])
    new_name = _need_new_name(df, new_name)
    return df.rename(columns={column: new_name}), f"Renamed '{column}' to '{new_name}'"


def try_convert(series: pd.Series, target: str, decimal: str = ".", date_order: str = "day"):
    """Return (converted column, counts of the original values that do not fit)."""
    text = parsing.as_text(series)
    if target == "categorical":
        return text, pd.Series(dtype="int64")
    if target == "numeric":
        if semantic_type(series) == NUMERIC:
            return series, pd.Series(dtype="int64")
        if semantic_type(series) == "boolean":
            return series.astype("Float64").astype("float64"), pd.Series(dtype="int64")
        values = parsing.convert_unique(
            text, lambda v: parsing.number_from_text(parsing.strip_number_decoration(v), decimal)
        )
        converted = parsing.numbers_to_series(values, series.index, series.name)
        if converted is None:
            raise PyBIError(f"'{series.name}' has numbers too large to store exactly. Keep it as text.")
    elif target == "datetime":
        if semantic_type(series) == DATETIME:
            return series, pd.Series(dtype="int64")
        stamps = parsing.convert_unique(text, lambda v: parsing.date_from_text(v, date_order))
        converted = pd.to_datetime(pd.Series(stamps, index=series.index, name=series.name))
    elif target == "boolean":
        def flag(v: str):
            word = v.casefold()
            return True if word in parsing.TRUE_WORDS else False if word in parsing.FALSE_WORDS else None
        converted = pd.Series(parsing.convert_unique(text, flag), index=series.index, name=series.name, dtype="boolean")
    else:
        raise PyBIError(f"Unknown type '{target}'.")
    failed = converted.isna() & series.notna()
    return converted, text[failed].value_counts()


def convert_type(df: pd.DataFrame, column: str, target: str, decimal: str = ".", date_order: str = "day",
                 allow_invalid: bool = False):
    _need(df, [column])
    converted, invalid = try_convert(df[column], target, decimal, date_order)
    count = int(invalid.sum())
    if count and not allow_invalid:
        examples = ", ".join(f"'{v}'" for v in invalid.index[:3])
        raise PyBIError(
            f"{count} value(s) in '{column}' cannot become {target}, for example {examples}. "
            "Tick the box to turn them into missing values, or fix them first."
        )
    if converted.notna().sum() == 0 and df[column].notna().any():
        raise PyBIError(f"No value in '{column}' can become {target}.")
    out = df.copy()
    out[column] = converted
    note = f" ({count} invalid value(s) became missing)" if count else ""
    return out, f"Converted '{column}' to {target}{note}"


def tidy_text(df: pd.DataFrame, columns: list[str], case: str = "keep"):
    _need(df, columns)
    change = {"keep": str, "lower": str.lower, "upper": str.upper, "title": str.title}[case]
    out, changed = df.copy(), 0
    for c in columns:
        if semantic_type(df[c]) != "categorical":
            raise PyBIError(f"'{c}' is not a text column.")
        out[c] = df[c].map(lambda v: change(" ".join(str(v).split())), na_action="ignore").astype(object)
        changed += int((out[c].notna() & (out[c] != df[c])).sum())
    return out, f"Tidied text in {', '.join(columns)} (trim spaces, case: {case}); {changed:,} value(s) changed"


def replace_value(df: pd.DataFrame, column: str, old: str, new: str):
    """Replace an exact value. An empty replacement means missing."""
    _need(df, [column])
    match = parsing.as_text(df[column]) == old
    if not match.any():
        raise PyBIError(f"'{old}' does not appear in '{column}'.")
    out = df.copy()
    if new.strip() == "":
        out[column] = df[column].mask(match)
        shown = "missing"
    else:
        replacement = _typed_constant(df[column], new)
        out[column] = df[column].where(~match, replacement)
        shown = f"'{new}'"
    return out, f"Replaced '{old}' with {shown} in '{column}' ({int(match.sum()):,} value(s))"


def outliers(df: pd.DataFrame, columns: list[str], method: str = "clip", k: float = 1.5):
    _need_numeric(df, columns, "Outlier handling")
    out, keep, touched = df.copy(), pd.Series(True, index=df.index), []
    for c in columns:
        low, high = outlier_limits(df[c], k)  # limits come from the same input for every column
        mask = (df[c] < low) | (df[c] > high)
        touched.append(f"{c}: {int(mask.sum())} outside [{low:.6g}, {high:.6g}]")
        if method == "clip":
            out[c] = df[c].clip(low, high)
        else:
            keep &= ~mask
    if method == "remove":
        out = out[keep].reset_index(drop=True)
        if out.empty:
            raise PyBIError("This would remove every row.")
    return out, f"{'Clipped' if method == 'clip' else 'Removed'} outliers ({'; '.join(touched)})"


def keep_range(df: pd.DataFrame, column: str, low: float, high: float, keep_missing: bool = True):
    """Keep rows inside limits chosen by the user (a known valid range)."""
    _need_numeric(df, [column], "A valid range")
    if low > high:
        raise PyBIError("The minimum is larger than the maximum.")
    mask = df[column].between(low, high) | (df[column].isna() & keep_missing)
    if not mask.any():
        raise PyBIError("No row falls inside this range.")
    return df[mask].reset_index(drop=True), f"Kept rows where '{column}' is between {low:g} and {high:g}"


def calculate(df: pd.DataFrame, new_name: str, left: str, operator: str, right_column: str | None = None,
              right_value: float | None = None):
    new_name = _need_new_name(df, new_name)
    _need_numeric(df, [left] + ([right_column] if right_column else []), "A calculation")
    if right_column is None and right_value is None:
        raise PyBIError("Choose a second column or type a number.")
    a, b = df[left].astype("float64"), df[right_column].astype("float64") if right_column else float(right_value)
    if operator == "+":
        result = a + b
    elif operator == "-":
        result = a - b
    elif operator == "*":
        result = a * b
    elif operator == "/":
        result = (a / b if right_column or b != 0 else a * np.nan).replace([np.inf, -np.inf], np.nan)
    else:
        raise PyBIError(f"Unknown operator '{operator}'.")
    out = df.copy()
    out[new_name] = result
    by_zero = int((result.isna() & a.notna() & (b.notna() if right_column else True)).sum())
    note = f" ({by_zero} division(s) by zero are missing)" if by_zero else ""
    return out, f"Calculated '{new_name}' = {left} {operator} {right_column or f'{right_value:g}'}{note}"


def date_part(df: pd.DataFrame, column: str, part: str):
    _need(df, [column])
    if semantic_type(df[column]) != DATETIME:
        raise PyBIError(f"'{column}' is not a date. Convert it first.")
    if part not in DATE_PARTS:
        raise PyBIError(f"Unknown date part '{part}'.")
    name = _need_new_name(df, f"{column}_{part}")
    out = df.copy()
    if part == "weekday":
        out[name] = df[column].dt.day_name().astype(object)
    else:
        values = getattr(df[column].dt, part)
        out[name] = values.astype("float64") if values.isna().any() else values.astype("int64")
    return out, f"Extracted {part} from '{column}' into '{name}'"


OPERATIONS: dict[str, Callable] = {
    f.__name__: f
    for f in (drop_missing, impute, drop_duplicates, drop_columns, rename_column, convert_type, tidy_text,
              replace_value, outliers, keep_range, calculate, date_part)
}


# --------------------------------------------------------------------- recipes
def apply_step(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, StepResult]:
    if step.op not in OPERATIONS:
        raise PyBIError(f"Unknown cleaning step '{step.op}'.")
    try:
        out, description = OPERATIONS[step.op](df, **step.params)
    except (TypeError, KeyError) as exc:
        raise PyBIError(f"The step '{step.op}' has invalid settings: {exc}") from exc
    if out.empty:
        raise PyBIError("This step would remove every row, so it was not applied.")
    result = StepResult(description, len(df), len(out), int(df.isna().sum().sum()), int(out.isna().sum().sum()))
    return out, result


def replay(original: pd.DataFrame, recipe: list[Step]) -> tuple[pd.DataFrame, list[StepResult]]:
    """Apply every step in order, starting from the untouched original."""
    df, history = original, []
    for number, step in enumerate(recipe, start=1):
        try:
            df, result = apply_step(df, step)
        except PyBIError as exc:
            raise PyBIError(f"Step {number} ({step.op}) failed: {exc}") from exc
        history.append(result)
    return df, history


def leaks_into_test(step: Step) -> bool:
    """True when the step learns a value from all rows, including future test rows."""
    return step.op == "outliers" or (step.op == "impute" and step.params.get("strategy") in _LEAKY_STRATEGIES)


def recipe_to_json(recipe: list[Step]) -> str:
    return json.dumps({"pybi_recipe": 1, "steps": [asdict(s) for s in recipe]}, indent=2, ensure_ascii=False)


def recipe_from_json(text: str | bytes) -> list[Step]:
    try:
        content = json.loads(text)
        steps = content["steps"]
        return [Step(str(s["op"]), dict(s["params"])) for s in steps]
    except (ValueError, KeyError, TypeError) as exc:
        raise PyBIError("This is not a PyBI recipe file.") from exc
