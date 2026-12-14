"""The form that creates or edits a chart. Used by two pages."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from pybi.core import metrics
from pybi.core.charts import ADDITIVE, AGGREGATED, KINDS, PARTS_OF_WHOLE, ROLES, ChartSpec, default_title
from pybi.core.metrics import COUNT_ROWS, DATE_GRAINS
from pybi.core.profiling import DATETIME, NUMERIC, schema


def _index(options: list, value) -> int:
    return options.index(value) if value in options else 0


def edit(df: pd.DataFrame, spec: ChartSpec, key: str) -> ChartSpec:
    """Show only the settings and columns that fit the chosen chart type."""
    columns = schema(df)
    kinds = list(KINDS)
    kind = st.selectbox("Chart type", kinds, _index(kinds, spec.kind), key=f"{key}_kind",
                        format_func=lambda k: f"{k.capitalize()}: {KINDS[k].lower()}")
    key = f"{key}_{kind}"  # each chart type keeps its own choices
    new = replace(spec, kind=kind, x=None, y=None, color=None, columns=())

    def pick(label: str, role: str, optional: bool = False) -> str | None:
        fitting = [c for c, t in columns.items() if t in ROLES[kind][role]]
        options = ([None] if optional else []) + fitting
        if not fitting and not optional:
            st.warning(f"No column fits {label}. This chart needs {' or '.join(sorted(ROLES[kind][role]))}.")
            return None
        return st.selectbox(label, options, _index(options, getattr(spec, role)), key=f"{key}_{role}",
                            format_func=lambda c: "(none)" if c is None else c)

    if kind == "heatmap":
        numbers = [c for c, t in columns.items() if t == NUMERIC]
        chosen = [c for c in spec.columns if c in numbers] or numbers[:10]
        new = replace(new, columns=tuple(st.multiselect("Numeric columns", numbers, chosen, key=f"{key}_columns")))
    if "x" in ROLES[kind]:
        new = replace(new, x=pick("Groups" if kind in PARTS_OF_WHOLE and kind != "area" else "X axis", "x"))
    if kind in AGGREGATED:
        new = _measure(new, spec, columns, key)
    elif "y" in ROLES[kind]:
        new = replace(new, y=pick("Y axis" if kind == "scatter" else "Values", "y"))
    if "color" in ROLES[kind]:
        label = "Outer groups" if kind == "treemap" else "Split by" if kind in ("box", "violin") else "Colour"
        new = replace(new, color=pick(label, "color", optional=True))
    if kind in ("bar", "line", "area") and columns.get(new.x) == DATETIME:
        grains = [None, *DATE_GRAINS]
        grain = st.selectbox("Group dates by", grains, _index(grains, spec.grain or "month"), key=f"{key}_grain", format_func=lambda g: g or "exact value")
        new = replace(new, grain=grain)
    else:
        new = replace(new, grain=None)
    with st.expander("Presentation"):
        new = _presentation(new, spec, key)
    return new


def _measure(new: ChartSpec, spec: ChartSpec, columns: dict[str, str], key: str) -> ChartSpec:
    """Choose the column first, then only the calculations that make sense for it."""
    options = [None, *columns]
    y = st.selectbox("Value", options, _index(options, spec.y), key=f"{key}_y", format_func=lambda c: "Number of rows" if c is None else c)
    if y is None:
        return replace(new, y=None, aggregation=COUNT_ROWS)
    allowed = metrics.allowed_aggregations(columns[y])
    if new.kind in PARTS_OF_WHOLE:
        allowed = [a for a in allowed if a in ADDITIVE]
    preferred = spec.aggregation if spec.aggregation in allowed else "sum" if "sum" in allowed else allowed[0]
    aggregation = st.selectbox("Calculation", allowed, allowed.index(preferred), key=f"{key}_aggregation_{y}")
    return replace(new, y=y, aggregation=aggregation)


def _presentation(new: ChartSpec, spec: ChartSpec, key: str) -> ChartSpec:
    changes: dict = {"title": st.text_input("Title", spec.title, key=f"{key}_title", placeholder=default_title(new))}
    if new.kind not in ("pie", "donut", "treemap", "heatmap"):
        a, b = st.columns(2)
        changes["x_label"] = a.text_input("X label", spec.x_label, key=f"{key}_xlabel")
        changes["y_label"] = b.text_input("Y label", spec.y_label, key=f"{key}_ylabel")
    if new.kind != "heatmap":
        changes["unit"] = st.text_input("Unit", spec.unit, key=f"{key}_unit", placeholder="for example DZD, °C, kWh")
    if new.kind == "bar":
        a, b = st.columns(2)
        changes["sort"] = a.selectbox("Order", ["value", "name"], _index(["value", "name"], spec.sort), key=f"{key}_sort")
        directions = ["auto", "vertical", "horizontal"]
        changes["orientation"] = b.selectbox("Direction", directions, _index(directions, spec.orientation), key=f"{key}_orientation")
        changes["top_n"] = st.slider("Maximum number of groups", 3, 60, min(60, max(3, spec.top_n)), key=f"{key}_top")
        if new.color and new.aggregation in ADDITIVE:
            changes["stacked"] = st.checkbox("Stack the colours", spec.stacked, key=f"{key}_stacked")
    if new.kind == "histogram":
        changes["bins"] = st.slider("Number of bars", 5, 100, min(100, max(5, spec.bins)), key=f"{key}_bins")
    if new.kind == "scatter":
        changes["trend"] = st.checkbox("Show the trend line", spec.trend, key=f"{key}_trend")
    return replace(new, **changes)
