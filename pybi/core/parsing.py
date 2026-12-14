"""Turn text into numbers, dates and booleans without guessing.

Every function here works on plain strings. The rule is strict: if a column can
be read in two different ways, it is reported as "ambiguous" and left as text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

AMBIGUOUS = "ambiguous"

# Each style maps to (decimal mark, thousands mark).
_STYLES = {".": (".", ","), ",": (",", ".")}


def _number_pattern(decimal: str, thousands: str) -> re.Pattern:
    d, t = re.escape(decimal), re.escape(thousands)
    plain = rf"\d+(?:{d}\d*)?|{d}\d+"
    grouped = rf"\d{{1,3}}(?:{t}\d{{3}})+(?:{d}\d+)?"
    return re.compile(rf"[+-]?(?:{grouped}|{plain})(?:[eE][+-]?\d+)?", re.ASCII)


_NUMBER = {mark: _number_pattern(*style) for mark, style in _STYLES.items()}
_PLAIN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_LEADING_ZERO = re.compile(r"[+-]?0\d+", re.ASCII)
_DECORATION = re.compile(r"[\s  $€£¥%]|\bDZD\b|\bDA\b")

_TIME = r"(?:[T ](\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?\s*(Z|[+-]\d{2}:?\d{2})?)?"
_YEAR_FIRST = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})" + _TIME, re.ASCII)
_YEAR_LAST = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})" + _TIME, re.ASCII)

TRUE_WORDS = {"true", "yes", "y", "1", "oui", "vrai", "on"}
FALSE_WORDS = {"false", "no", "n", "0", "non", "faux", "off"}


# --------------------------------------------------------------------- numbers
def has_leading_zeros(values: Iterable[str]) -> bool:
    """'00123' is an identifier (postcode, badge). Reading it as 123 loses data."""
    return any(_LEADING_ZERO.fullmatch(v) for v in values)


def detect_decimal(values: list[str]) -> str | None:
    """Return '.', ',', 'ambiguous', or None when the values are not all numbers."""
    if not values:
        return None
    if all(_PLAIN.fullmatch(v) for v in values):
        return "."
    fits = [mark for mark, pattern in _NUMBER.items() if all(pattern.fullmatch(v) for v in values)]
    if len(fits) == 2:
        return AMBIGUOUS  # for example a column holding only "1,234" and "5"
    return fits[0] if fits else None


def number_from_text(text: str, decimal: str = ".") -> int | float | None:
    """Parse one number exactly. Whole numbers stay integers."""
    if not _NUMBER[decimal].fullmatch(text):
        return None
    mark, thousands = _STYLES[decimal]
    cleaned = text.replace(thousands, "").replace(mark, ".")
    try:
        return int(cleaned)
    except ValueError:
        value = float(cleaned)
        return value if np.isfinite(value) else None


def strip_number_decoration(text: str) -> str:
    """Remove spaces, currency signs and % so that '$1 200' reads as 1200."""
    return _DECORATION.sub("", text)


# ----------------------------------------------------------------------- dates
def detect_date_order(values: list[str]) -> str | None:
    """Return 'iso', 'day', 'month', 'ambiguous' or None when not all are dates."""
    if not values:
        return None
    if all(_YEAR_FIRST.fullmatch(v) for v in values):
        return "iso"
    matches = [_YEAR_LAST.fullmatch(v) for v in values]
    if not all(matches):
        return None
    first_over_12 = any(int(m[1]) > 12 for m in matches)
    second_over_12 = any(int(m[2]) > 12 for m in matches)
    if first_over_12 and second_over_12:
        return None  # two conventions mixed in one column
    if first_over_12:
        return "day"
    return "month" if second_over_12 else AMBIGUOUS


def date_from_text(text: str, order: str) -> pd.Timestamp:
    """Parse one date. Returns NaT when the text is not a real calendar date."""
    match = _YEAR_FIRST.fullmatch(text)
    if match:
        year, month, day = match[1], match[2], match[3]
    else:
        match = _YEAR_LAST.fullmatch(text)
        if not match:
            return pd.NaT
        year = match[3]
        day, month = (match[1], match[2]) if order == "day" else (match[2], match[1])
    hour, minute, second, zone = match[4] or "0", match[5] or "00", match[6] or "00", match[7] or ""
    iso = f"{year}-{int(month):02d}-{int(day):02d}T{int(hour):02d}:{minute}:{second}{zone}"
    try:
        stamp = pd.Timestamp(iso)
    except (ValueError, OverflowError):
        return pd.NaT
    return stamp.tz_convert("UTC").tz_localize(None) if stamp.tzinfo else stamp


# -------------------------------------------------------------- column helpers
def label_text(value) -> str:
    """Readable text for any value. 3.0 becomes '3' so labels stay natural."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer() and abs(value) < 2**53:
        return str(int(value))
    if isinstance(value, pd.Timestamp) and value == value.normalize():
        return value.strftime("%Y-%m-%d")
    return str(value)


def as_text(series: pd.Series) -> pd.Series:
    """Convert to text while keeping missing values missing."""
    out = series.astype(object)
    present = out.notna().to_numpy()
    values = np.full(len(out), np.nan, dtype=object)
    values[present] = [label_text(v) for v in out[present]]
    return pd.Series(values, index=series.index, dtype=object, name=series.name)


def convert_unique(series: pd.Series, func) -> list:
    """Apply `func` once per distinct value, then spread the results to all rows.

    Missing stays None. This makes parsing a million repeated values fast.
    """
    codes, uniques = pd.factorize(series.astype(object))
    converted = [func(str(u).strip()) for u in uniques]
    return [None if code == -1 else converted[code] for code in codes]


def numbers_to_series(values: list, index: pd.Index, name) -> pd.Series | None:
    """Build a numeric column, or None if it cannot hold the values exactly."""
    present = [v for v in values if v is not None]
    all_whole = all(isinstance(v, int) for v in present)
    if all_whole and len(present) == len(values):
        if any(not -(2**63) <= v < 2**63 for v in present):
            return None
        return pd.Series(values, index=index, name=name, dtype="int64")
    # Missing values or decimals force floats, which are exact only up to 2^53.
    if any(isinstance(v, int) and abs(v) > 2**53 for v in present):
        return None
    floats = [np.nan if v is None else float(v) for v in values]
    return pd.Series(floats, index=index, name=name, dtype="float64")
