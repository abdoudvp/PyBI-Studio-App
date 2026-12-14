"""Read a file into a typed DataFrame and explain every decision made."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import warnings
from contextlib import closing
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import PurePath

import numpy as np
import pandas as pd

from pybi.core import parsing
from pybi.errors import PyBIError

DEFAULT_MISSING = ("", "NA", "N/A", "NaN", "nan", "null", "NULL", "#N/A")
DELIMITERS = {"Auto": None, "Comma ,": ",", "Semicolon ;": ";", "Tab": "\t", "Pipe |": "|"}
TEXT_FORMATS = {"csv", "tsv", "txt"}
EXCEL_FORMATS = {"xlsx", "xlsm"}
SQLITE_FORMATS = {"db", "sqlite", "sqlite3"}
SUPPORTED = sorted(TEXT_FORMATS | EXCEL_FORMATS | SQLITE_FORMATS | {"json", "jsonl", "parquet"})


@dataclass(frozen=True)
class LoadOptions:
    """Choices the user can change when the automatic reading is not right."""

    delimiter: str | None = None
    decimal: str = "auto"  # auto, "." or ","
    date_order: str = "auto"  # auto, day, month
    missing_markers: tuple[str, ...] = DEFAULT_MISSING
    sheet: str | None = None  # Excel sheet or SQLite table


@dataclass
class Dataset:
    """An imported dataset. `df` is never modified after loading."""

    name: str
    df: pd.DataFrame
    id: str
    size_bytes: int
    notes: list[str] = field(default_factory=list)


def extension(filename: str) -> str:
    return PurePath(filename).suffix.lower().lstrip(".")


def list_tables(filename: str, data: bytes) -> list[str]:
    """Sheets of a workbook or tables of a database. Empty for other formats."""
    ext = extension(filename)
    if ext in EXCEL_FORMATS:
        with _open_excel(data, ext) as book:
            return [str(s) for s in book.sheet_names]
    if ext in SQLITE_FORMATS:
        with closing(_open_sqlite(data)) as con:
            return _sqlite_tables(con)
    return []


def load(filename: str, data: bytes, options: LoadOptions | None = None) -> Dataset:
    """Load any supported file. Raises PyBIError with a clear message on failure."""
    options = options or LoadOptions()
    ext = extension(filename)
    if ext not in SUPPORTED:
        raise PyBIError(f"'.{ext}' files are not supported. Use one of: {', '.join(SUPPORTED)}.")
    if not data:
        raise PyBIError("This file is empty (0 bytes).")

    notes: list[str] = []
    try:
        if ext in TEXT_FORMATS:
            raw = _read_delimited(data, options, notes)
        elif ext in EXCEL_FORMATS:
            raw = _read_excel(data, ext, options)
        elif ext in SQLITE_FORMATS:
            raw = _read_sqlite(data, options)
        elif ext == "parquet":
            raw = pd.read_parquet(io.BytesIO(data)).reset_index(drop=True)
        else:
            raw = _read_json(data, ext)
    except PyBIError:
        raise
    except Exception as exc:  # third-party readers raise many different types
        raise PyBIError(f"The file could not be read as .{ext}. Details: {exc}") from exc

    if raw.shape[1] == 0 or len(raw) == 0:
        raise PyBIError("The file was read, but it contains no data rows.")

    raw.columns = _unique_headers(list(raw.columns), notes)
    # Only text files lack types. Elsewhere, text holding digits was text on purpose.
    parse_numbers = ext in TEXT_FORMATS
    columns = {c: _type_column(raw[c], options, parse_numbers, notes) for c in raw.columns}
    df = pd.DataFrame(columns, index=pd.RangeIndex(len(raw)))
    fingerprint = hashlib.sha256(data + repr(options).encode()).hexdigest()[:16]
    return Dataset(filename, df, fingerprint, len(data), notes)


# --------------------------------------------------------------------- readers
def _decode(data: bytes, notes: list[str]) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        notes.append("The file is not UTF-8, so it was read as Windows-1252. Check that accented letters look right.")
        return data.decode("cp1252", errors="replace")


def detect_delimiter(text: str) -> str:
    """Pick the separator that splits the first lines into the same number of columns."""
    sample = text[:100_000].splitlines()[:50]
    if len(text) > 100_000 and len(sample) > 1:
        sample = sample[:-1]  # the last line may be cut in half
    best, best_score = ",", (0.0, 0)
    for delimiter in (",", ";", "\t", "|"):
        widths = [len(row) for row in csv.reader(sample, delimiter=delimiter) if row]
        if not widths or widths[0] < 2:
            continue
        consistency = sum(w == widths[0] for w in widths) / len(widths)
        if (consistency, widths[0]) > best_score:
            best, best_score = delimiter, (consistency, widths[0])
    return best


def _read_delimited(data: bytes, options: LoadOptions, notes: list[str]) -> pd.DataFrame:
    text = _decode(data, notes)
    if not text.strip():
        raise PyBIError("This file contains only blank space.")
    if "\x00" in text:
        raise PyBIError("This looks like a binary file, not text. Check the file extension.")
    delimiter = options.delimiter or detect_delimiter(text)
    with warnings.catch_warnings():
        # pandas may only warn when it cuts off extra cells. Here that is an error.
        warnings.simplefilter("error", pd.errors.ParserWarning)
        try:
            table = pd.read_csv(
                io.StringIO(text), sep=delimiter, header=None, dtype=str, index_col=False,
                keep_default_na=False, na_values=list(options.missing_markers),
            )
        except (pd.errors.ParserError, pd.errors.ParserWarning) as exc:
            raise PyBIError(
                f"Some rows have more cells than the first row (separator {delimiter!r}). "
                f"Choose another separator or fix the file. Details: {exc}"
            ) from exc
    return _first_row_as_header(table)


def _first_row_as_header(table: pd.DataFrame) -> pd.DataFrame:
    header = ["" if pd.isna(h) else h for h in table.iloc[0]]
    return table.iloc[1:].set_axis(header, axis=1).reset_index(drop=True)


def _open_excel(data: bytes, ext: str) -> pd.ExcelFile:
    try:
        return pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
    except Exception as exc:
        raise PyBIError(f"This is not a valid .{ext} workbook. Details: {exc}") from exc


def _read_excel(data: bytes, ext: str, options: LoadOptions) -> pd.DataFrame:
    with _open_excel(data, ext) as book:
        sheet = options.sheet or book.sheet_names[0]
        if sheet not in book.sheet_names:
            raise PyBIError(f"Sheet '{sheet}' does not exist in this workbook.")
        table = book.parse(
            sheet, header=None, dtype=object, keep_default_na=False, na_values=list(options.missing_markers)
        )
    if len(table) < 2:
        raise PyBIError(f"Sheet '{sheet}' has no data rows.")
    return _first_row_as_header(table)


def _open_sqlite(data: bytes) -> sqlite3.Connection:
    if not data.startswith(b"SQLite format 3\x00"):
        raise PyBIError("This is not a valid SQLite database.")
    con = sqlite3.connect(":memory:")
    con.deserialize(data)  # in memory, so the user's file is never touched
    return con


def _sqlite_tables(con: sqlite3.Connection) -> list[str]:
    rows = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    return [r[0] for r in rows]


def _read_sqlite(data: bytes, options: LoadOptions) -> pd.DataFrame:
    with closing(_open_sqlite(data)) as con:
        tables = _sqlite_tables(con)
        if not tables:
            raise PyBIError("This database has no tables.")
        table = options.sheet or tables[0]
        if table not in tables:
            raise PyBIError(f"Table '{table}' does not exist in this database.")
        quoted = table.replace('"', '""')
        cursor = con.execute(f'SELECT * FROM "{quoted}"')
        names = [d[0] for d in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=names, dtype=object)


def _read_json(data: bytes, ext: str) -> pd.DataFrame:
    text = data.decode("utf-8-sig")
    if ext == "jsonl":
        content = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        content = json.loads(text)
    if isinstance(content, dict):
        lists = [v for v in content.values() if isinstance(v, list)]
        if len(content) == 1 and lists and all(isinstance(r, dict) for r in lists[0]):
            content = lists[0]  # {"data": [ ...records... ]}
        elif lists and len(lists) == len(content) and len({len(v) for v in lists}) == 1:
            return pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in content.items()})
        else:
            raise PyBIError("This JSON is not a table. Expected a list of records or equal-length columns.")
    if not isinstance(content, list) or not all(isinstance(r, dict) for r in content):
        raise PyBIError("This JSON is not a table. Expected a list of records such as [{...}, {...}].")
    flat = [_flatten(record) for record in content]
    names = list(dict.fromkeys(key for record in flat for key in record))
    return pd.DataFrame({n: pd.Series([r.get(n) for r in flat], dtype=object) for n in names})


def _flatten(record: dict, prefix: str = "") -> dict:
    """{'a': {'b': 1}} becomes {'a.b': 1}. Lists are kept as JSON text."""
    out = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, name + "."))
        else:
            out[name] = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
    return out


# ---------------------------------------------------------------------- typing
def _unique_headers(headers: list, notes: list[str]) -> list[str]:
    result: list[str] = []
    used: set[str] = set()
    for position, header in enumerate(headers, start=1):
        given = parsing.label_text(header).strip()
        base = given or f"column_{position}"
        name, n = base, 2
        while name in used:
            name, n = f"{base}_{n}", n + 1
        if not given:
            notes.append(f"Column {position} had no name. It is now '{name}'.")
        elif name != base:
            notes.append(f"Two columns are called '{base}'. The later one is now '{name}'.")
        used.add(name)
        result.append(name)
    return result


def _type_column(series: pd.Series, options: LoadOptions, parse_numbers: bool, notes: list[str]) -> pd.Series:
    """Give one column its final type: int64, float64, boolean, datetime64 or text."""
    name, dtype = series.name, series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        series = series.astype(object)
    elif pd.api.types.is_bool_dtype(dtype):
        return series.astype("boolean")
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        return _naive_utc(series, notes)
    elif pd.api.types.is_timedelta64_dtype(dtype):
        notes.append(f"'{name}' holds durations. They are stored as seconds.")
        return series.dt.total_seconds()
    elif pd.api.types.is_numeric_dtype(dtype):
        return _plain_numeric(series, notes)

    present = [v for v in series if not pd.api.types.is_scalar(v) or not pd.isna(v)]
    if not present:
        notes.append(f"'{name}' is completely empty.")
        return pd.Series(np.nan, index=series.index, dtype="float64", name=name)

    if all(isinstance(v, (bool, np.bool_)) for v in present):
        return series.astype(object).where(series.notna(), None).astype("boolean")
    if all(isinstance(v, (int, float, Decimal, np.number)) and not isinstance(v, bool) for v in present):
        return _numbers_from_objects(series, notes)
    if all(hasattr(v, "year") for v in present):  # date, datetime or Timestamp
        return _naive_utc(pd.to_datetime(series), notes)
    if not all(isinstance(v, str) for v in present):
        notes.append(f"'{name}' mixes several kinds of values (for example numbers and text). It is kept as text.")
        return parsing.as_text(series)
    return _infer_text(series, options, parse_numbers, notes)


def _plain_numeric(series: pd.Series, notes: list[str]) -> pd.Series:
    if pd.api.types.is_integer_dtype(series.dtype):
        too_large = bool((series.dropna() > np.iinfo("int64").max).any())
        if not series.isna().any() and not too_large:
            return series.astype("int64")
        if too_large or bool((series.dropna().abs() > 2**53).any()):
            notes.append(f"'{series.name}' has numbers too large to store exactly. It is kept as text.")
            return parsing.as_text(series)
    out = series.astype("float64")
    infinite = int(np.isinf(out).sum())
    if infinite:
        notes.append(f"'{series.name}' had {infinite} infinite value(s). They are now missing.")
        out = out.replace([np.inf, -np.inf], np.nan)
    return out


def _numbers_from_objects(series: pd.Series, notes: list[str]) -> pd.Series:
    values = [None if pd.isna(v) else int(v) if isinstance(v, (int, np.integer)) else float(v) for v in series]
    result = parsing.numbers_to_series(values, series.index, series.name)
    if result is None:
        notes.append(f"'{series.name}' has numbers too large to store exactly. It is kept as text.")
        return parsing.as_text(series)
    return _plain_numeric(result, notes)


def _naive_utc(series: pd.Series, notes: list[str]) -> pd.Series:
    if getattr(series.dt, "tz", None) is not None:
        notes.append(f"'{series.name}' had a time zone. Times are converted to UTC.")
        return series.dt.tz_convert("UTC").dt.tz_localize(None)
    return series


def _infer_text(series: pd.Series, options: LoadOptions, parse_numbers: bool, notes: list[str]) -> pd.Series:
    """Convert a text column only when every single value qualifies."""
    name = series.name
    distinct = list(dict.fromkeys(str(v).strip() for v in series.dropna().unique()))

    if {v.casefold() for v in distinct} <= {"true", "false"}:
        flags = parsing.convert_unique(series, lambda v: v.casefold() == "true")
        return pd.Series(flags, index=series.index, name=name, dtype="boolean")

    if parse_numbers:
        decimal = parsing.detect_decimal(distinct)
        if options.decimal != "auto" and decimal is not None:
            fits = all(parsing.number_from_text(v, options.decimal) is not None for v in distinct)
            decimal = options.decimal if fits else None
        if decimal == parsing.AMBIGUOUS:
            example = next(v for v in distinct if "," in v or "." in v)
            notes.append(
                f"'{name}' is ambiguous: '{example}' could use the comma as a decimal or a thousands mark. "
                "It is kept as text. Choose the decimal mark in the reading options to convert it."
            )
            return parsing.as_text(series)
        if decimal is not None:
            return _text_to_numbers(series, distinct, decimal, notes)

    order = parsing.detect_date_order(distinct)
    if order == parsing.AMBIGUOUS and options.date_order != "auto":
        order = options.date_order
    if order == parsing.AMBIGUOUS:
        notes.append(
            f"'{name}' is ambiguous: '{distinct[0]}' could be day/month or month/day. "
            "It is kept as text. Choose the date order in the reading options to convert it."
        )
    elif order is not None:
        stamps = parsing.convert_unique(series, lambda v: parsing.date_from_text(v, order))
        dates = pd.to_datetime(pd.Series(stamps, index=series.index, name=name))
        if dates.notna().sum() == series.notna().sum():
            return dates
        notes.append(f"'{name}' looks like dates, but some do not exist in the calendar. It is kept as text.")
    return parsing.as_text(series)


def _text_to_numbers(series: pd.Series, distinct: list[str], decimal: str, notes: list[str]) -> pd.Series:
    if parsing.has_leading_zeros(distinct):
        notes.append(f"'{series.name}' has codes with leading zeros (like 007). It is kept as text so the zeros stay.")
        return parsing.as_text(series)
    numbers = parsing.convert_unique(series, lambda v: parsing.number_from_text(v, decimal))
    result = parsing.numbers_to_series(numbers, series.index, series.name)
    if result is None:
        notes.append(f"'{series.name}' has numbers too large to store exactly. It is kept as text.")
        return parsing.as_text(series)
    return result
