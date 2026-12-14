"""Page: filters, KPIs and linked charts. All use the same filtered records."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from pybi.core import metrics, parsing
from pybi.core.filters import KIND_FOR_TYPE, Filter
from pybi.core.metrics import KPI
from pybi.core.profiling import NUMERIC, columns_of, quality_warnings, schema
from pybi.ui import state
from pybi.ui.components import csv_bytes, draw, guard, header

MAX_CHOICES = 1000


def render() -> None:
    # Filters are read first so that the lineage bar, KPIs and charts all agree.
    header_area = st.container()
    if state.dataset() is not None:
        with st.sidebar:
            _filter_panel(state.cleaned())
    with header_area:
        header("Dashboard & KPIs", "Filters are in the side menu. Every number and chart below uses the same filtered records.")
    data = state.filtered()
    if data.empty:
        st.warning("No records match these filters. Widen or reset them.")
    _kpis(data)
    _charts(data)
    st.download_button(
        f"Download the {len(data):,} filtered records (CSV)",
        csv_bytes(f"{state.version()}{state.get('report').filters}", data), "filtered_data.csv", "text/csv",
    )


# --------------------------------------------------------------------- filters
def _filter_panel(df: pd.DataFrame) -> None:
    st.subheader("Filters")
    report, columns = state.get("report"), schema(df)
    key = f"filter_{state.get('revision')}"
    stored = {f.column: f for f in report.filters if f.column in columns}
    shown = [c for c in st.session_state.get("filter_columns", []) if c in columns]
    start = list(dict.fromkeys([*stored, *shown]))
    chosen = st.multiselect("Filter by", list(columns), start, key=f"{key}_columns", placeholder="Choose columns")
    st.session_state.filter_columns = chosen
    widgets = {"category": _category, "range": _range, "date": _date}
    active = []
    for name in chosen:
        kind = KIND_FOR_TYPE[columns[name]]
        old = stored.get(name)
        made = widgets[kind](df[name], old if old and old.kind == kind else None, f"{key}_{name}")
        if made is not None:
            active.append(made)
    report.filters = active
    if st.button("Reset filters", width="stretch", disabled=not chosen):
        report.filters = []
        st.session_state.filter_columns = []
        state.refresh_widgets()
        st.rerun()


def _keep_missing(series: pd.Series, old: Filter | None, key: str) -> bool:
    gaps = int(series.isna().sum())
    if not gaps:
        return False
    return st.checkbox(f"Include {gaps:,} row(s) with no {series.name}", old.include_missing if old else False, key=f"{key}_missing")


def _category(series: pd.Series, old: Filter | None, key: str) -> Filter | None:
    counts = parsing.as_text(series).value_counts()
    options = sorted(counts.index[:MAX_CHOICES])
    if len(counts) > MAX_CHOICES:
        st.caption(f"'{series.name}' has {len(counts):,} values. The {MAX_CHOICES:,} most frequent are listed.")
    values = st.multiselect(series.name, options, [v for v in (old.values if old else ()) if v in options], key=f"{key}_values", placeholder="All values")
    keep = _keep_missing(series, old, key)
    return Filter(series.name, "category", tuple(values), include_missing=keep) if values else None


def _range(series: pd.Series, old: Filter | None, key: str) -> Filter | None:
    present = series.dropna()
    if present.nunique() < 2:
        st.caption(f"'{series.name}' does not vary, so it cannot be filtered.")
        return None
    low, high = present.min(), present.max()
    whole = pd.api.types.is_integer_dtype(series.dtype) or bool((present % 1 == 0).all())
    if whole:
        low, high, step, form = int(low), int(high), 1, "%d"
    else:
        low, high = float(low), float(high)
        digits = max(0, 2 - math.floor(math.log10(high - low)))
        step, form = 10.0**-digits, f"%.{digits}f"
    kind = type(low)
    start = (min(max(kind(old.low), low), high), max(min(kind(old.high), high), low)) if old else (low, high)
    a, b = st.columns(2)  # typed limits are exact; a slider would round decimals
    chosen_low = a.number_input(f"{series.name} from", low, high, start[0], step, form, key=f"{key}_low")
    chosen_high = b.number_input("to", low, high, start[1], step, form, key=f"{key}_high")
    if chosen_low > chosen_high:
        st.error("The minimum is larger than the maximum, so this filter is off.")
        return None
    keep = _keep_missing(series, old, key)
    if (chosen_low, chosen_high) == (low, high) and (keep or not series.isna().any()):
        return None  # nothing is excluded
    return Filter(series.name, "range", low=chosen_low, high=chosen_high, include_missing=keep)


def _date(series: pd.Series, old: Filter | None, key: str) -> Filter | None:
    present = series.dropna()
    if present.empty:
        st.caption(f"'{series.name}' has no dates.")
        return None
    low, high = present.min().date(), present.max().date()
    start = (low, high)
    if old:
        start = (min(max(pd.Timestamp(old.low).date(), low), high), max(min(pd.Timestamp(old.high).date(), high), low))
    chosen = st.date_input(series.name, start, low, high, key=f"{key}_dates")
    if not isinstance(chosen, tuple) or len(chosen) != 2:
        st.caption("Choose an end date to activate this filter.")
        return None
    keep = _keep_missing(series, old, key)
    if chosen == (low, high) and (keep or not series.isna().any()):
        return None
    return Filter(series.name, "date", low=chosen[0].isoformat(), high=chosen[1].isoformat(), include_missing=keep)


# ------------------------------------------------------------------------ KPIs
def _kpis(data: pd.DataFrame) -> None:
    report, full = state.get("report"), state.cleaned()
    title, manage = st.columns([4, 1], vertical_alignment="center")
    title.subheader("Key indicators")
    with manage.popover("Edit KPIs", icon=":material/tune:", width="stretch"):
        _new_kpi(full)
        _remove_kpi()
    if not report.kpis:
        st.caption("No KPI yet.")
        if st.button("Create starter KPIs"):
            report.kpis = _starter_kpis(full)
            st.rerun()
    for start in range(0, len(report.kpis), 4):
        for column, kpi in zip(st.columns(4), report.kpis[start:start + 4]):
            with column, guard():
                value = metrics.format_value(metrics.compute(data, kpi.aggregation, kpi.column), kpi.decimals, kpi.unit)
                overall = metrics.format_value(metrics.compute(full, kpi.aggregation, kpi.column), kpi.decimals, kpi.unit)
                st.metric(kpi.label, value, help=metrics.measure_label(kpi.aggregation, kpi.column))
                if report.filters:
                    st.caption(f"Without filters: {overall}")


def _new_kpi(df: pd.DataFrame) -> None:
    columns = schema(df)
    column = st.selectbox("Column", [None, *columns], format_func=lambda c: "Number of rows" if c is None else c, key="kpi_column")
    aggregation = st.selectbox("Calculation", metrics.allowed_aggregations(columns[column] if column else None), key=f"kpi_aggregation_{column}")
    default = metrics.measure_label(aggregation, column).capitalize() if column is None else metrics.measure_label(aggregation, column)
    label = st.text_input("Label", placeholder=default, key="kpi_label")
    a, b = st.columns(2)
    decimals = a.number_input("Decimals", 0, 6, 2, key="kpi_decimals")
    unit = b.text_input("Unit", key="kpi_unit")
    if st.button("Add this KPI", type="primary"):
        state.get("report").kpis.append(KPI(label.strip() or default, aggregation, column, int(decimals), unit.strip()))
        st.rerun()


def _remove_kpi() -> None:
    kpis = state.get("report").kpis
    if not kpis:
        return
    st.divider()
    chosen = st.selectbox("Existing KPI", range(len(kpis)), format_func=lambda i: kpis[i].label, key=f"kpi_remove_{len(kpis)}")
    if st.button("Remove this KPI", icon=":material/delete:"):
        kpis.pop(chosen)
        st.rerun()


def _starter_kpis(df: pd.DataFrame) -> list[KPI]:
    identifiers = {w.column for w in quality_warnings(df) if "identifier" in w.message}
    numbers = [c for c in columns_of(df, NUMERIC) if c not in identifiers][:3]
    return [KPI("Records", metrics.COUNT_ROWS), *(KPI(f"Average {c}", "mean", c) for c in numbers)]


# ---------------------------------------------------------------------- charts
def _charts(data: pd.DataFrame) -> None:
    report = state.get("report")
    st.subheader("Charts")
    if not report.charts:
        st.caption("Charts you add in **Visualization** appear here.")
        return
    grid = st.columns(report.layout_columns)
    for i, spec in enumerate(report.charts):
        with grid[i % report.layout_columns], st.container(border=True):
            draw(spec, data, f"dashboard_{spec.id}")
