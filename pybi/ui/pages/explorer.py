"""Page: understand the dataset before changing anything."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from pybi.core import insights
from pybi.core.charts import ChartSpec
from pybi.core.metrics import COUNT_ROWS
from pybi.core.profiling import DATETIME, HEALTH_FORMULA, NUMERIC, columns_of, schema
from pybi.ui import state
from pybi.ui.components import draw, header, profile, table

_PERCENT = {"Missing %": st.column_config.ProgressColumn("Missing %", format="%.1f%%", min_value=0, max_value=100)}


def render() -> None:
    header("Data Explorer", "Structure, statistics and quality of the data.")
    source = st.segmented_control("Data", ["Cleaned", "Original"], default="Cleaned", key="explorer_source") or "Cleaned"
    original = source == "Original"
    df = state.dataset().df if original else state.cleaned()
    key = state.dataset().id if original else state.version()
    facts = profile(key, df)
    _health(facts)
    tabs = st.tabs(["Columns", "One column", "Correlations", "Observations", "Table"])
    with tabs[0]:
        table(facts["overview"], column_config=_PERCENT)
        if len(facts["numeric"]):
            st.subheader("Numeric columns")
            table(facts["numeric"])
            st.caption("Missing values are ignored. The standard deviation divides by n-1. "
                       "Outliers lie more than 1.5 interquartile ranges outside the quartiles.")
        if len(facts["dates"]):
            st.subheader("Date columns")
            table(facts["dates"])
    with tabs[1]:
        _one_column(df, facts["overview"])
    with tabs[2]:
        numbers = columns_of(df, NUMERIC)
        if len(numbers) < 2:
            st.info("Correlations need at least two numeric columns.")
        else:
            chosen = st.multiselect("Columns", numbers, numbers[:12], key=f"corr_{key}")
            draw(ChartSpec("heatmap", columns=tuple(chosen)), df, "explorer_heatmap")
    with tabs[3]:
        found = insights.observations(df)
        if not found:
            st.info("Nothing stands out.")
        for line in found:
            st.markdown(f"- {line}")
    with tabs[4]:
        table(df)


def _health(facts: dict) -> None:
    health = facts["health"]
    a, b, c, d = st.columns(4)
    a.metric("Health score", f"{health.score:.1f} / 100", help=f"Formula: {HEALTH_FORMULA}")
    b.metric("Completeness", f"{health.completeness:.1f}%", help="Share of cells that are filled")
    c.metric("Uniqueness", f"{health.uniqueness:.1f}%", help="Share of rows that are not an exact repeat of an earlier row")
    d.metric("Consistency", f"{health.consistency:.1f}%", help="Share of columns without a structural problem")
    if facts["warnings"]:
        with st.expander(f"{len(facts['warnings'])} quality warning(s)", expanded=True):
            table(pd.DataFrame([{"Column": w.column, "Found": w.message, "Suggestion": w.suggestion} for w in facts["warnings"]]))
    else:
        st.success("No quality problem found.")


def _one_column(df: pd.DataFrame, overview: pd.DataFrame) -> None:
    name = st.selectbox("Column", list(df.columns), key="explorer_column")
    kind = schema(df)[name]
    left, right = st.columns([3, 1])
    with left:
        if kind == NUMERIC:
            draw(ChartSpec("histogram", x=name), df, "explorer_one")
        elif kind == DATETIME:
            draw(ChartSpec("line", x=name, aggregation=COUNT_ROWS, grain="month"), df, "explorer_one")
        else:
            draw(ChartSpec("bar", x=name, aggregation=COUNT_ROWS), df, "explorer_one")
    row = overview.set_index("Column").loc[name]
    right.metric("Type", row["Type"])
    right.metric("Distinct values", f"{row['Distinct']:,}")
    right.metric("Missing", f"{row['Missing']:,} ({row['Missing %']:.1f}%)")
