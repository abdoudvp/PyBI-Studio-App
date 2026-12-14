"""Pieces shared by several pages."""

from __future__ import annotations

from contextlib import contextmanager
from html import escape

import pandas as pd
import streamlit as st

from pybi.core import charts, profiling
from pybi.core.charts import ChartSpec
from pybi.errors import PyBIError
from pybi.ui import state

_CSS = """
<style>
.block-container{padding-top:3.2rem;padding-bottom:4rem;max-width:1320px}
h1{font-size:1.75rem!important;font-weight:650!important;letter-spacing:-.01em;padding-bottom:.2rem!important}
h2{font-size:1.25rem!important;font-weight:600!important} h3{font-size:1.05rem!important;font-weight:600!important}
.lineage{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;margin:.2rem 0 1.1rem}
.lineage div{background:#fff;padding:9px 14px 10px;position:relative}
.lineage div:first-child{border-radius:8px 0 0 8px} .lineage div:last-child{border-radius:0 8px 8px 0}
.lineage span{font-size:.8rem;color:#50625e;display:block} .lineage b{font-size:1.02rem;font-weight:600}
.lineage i{position:absolute;left:0;bottom:0;height:3px;background:#0b7a5f}
[data-testid="stMetric"]{background:#fff;border-radius:8px;padding:12px 16px}
[data-testid="stMetricValue"]{font-size:1.5rem}
@media(max-width:640px){.lineage{grid-template-columns:1fr}.lineage div{border-radius:0!important}}
</style>
"""


def apply_style() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str, needs_data: bool = True) -> None:
    """Title, lineage bar and pending messages. Stops the page when there is no data."""
    st.title(title)
    st.caption(subtitle)
    if needs_data and state.dataset() is None:
        st.info("No dataset yet. Open **Data Import** in the menu and load a file or a sample.", icon=":material/upload_file:")
        st.stop()
    if state.dataset() is not None:
        lineage()
    messages = state.get("flash")
    # The slot always exists. Without it, a message that disappears would move
    # everything below, and Streamlit would reset the open tab.
    slot = st.container()
    for kind, message in messages:
        getattr(slot, kind)(message)
    messages.clear()


def lineage_text() -> str:
    original, clean, shown = len(state.dataset().df), len(state.cleaned()), len(state.filtered())
    return f"{original:,} rows imported, {clean:,} after cleaning, {shown:,} after filters"


def lineage() -> None:
    """Show which data the user is looking at: imported, cleaned, filtered."""
    original, clean, shown = len(state.dataset().df), len(state.cleaned()), len(state.filtered())
    steps, active = len(state.get("recipe")), len(state.get("report").filters)
    parts = (
        (f"Imported: {escape(state.dataset().name)}", original, original),
        (f"Cleaned: {steps} step(s)", clean, original), (f"Filtered: {active} filter(s)", shown, original),
    )
    cells = "".join(
        f'<div><span>{label}</span><b>{rows:,} rows</b><i style="width:{100 * rows / max(total, 1):.1f}%"></i></div>'
        for label, rows, total in parts
    )
    st.markdown(f'<div class="lineage">{cells}</div>', unsafe_allow_html=True)


@contextmanager
def guard():
    """Show a PyBIError as a message and keep the rest of the page working."""
    try:
        yield
    except PyBIError as exc:
        st.error(str(exc), icon=":material/error:")


@st.cache_data(show_spinner=False, max_entries=20)
def csv_bytes(key: str, _df: pd.DataFrame) -> bytes:
    """UTF-8 with a marker, so that Excel shows accented letters correctly."""
    return _df.to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner="Profiling the data…", max_entries=10)
def profile(key: str, _df: pd.DataFrame) -> dict:
    return {
        "overview": profiling.overview(_df), "numeric": profiling.numeric_summary(_df), "dates": profiling.date_summary(_df),
        "warnings": profiling.quality_warnings(_df), "health": profiling.health(_df),
    }


def table(df: pd.DataFrame, limit: int = 1000, **options) -> None:
    """Show a table. Long ones are cut on screen only, and this is stated."""
    whole_days = {  # hide "00:00:00" when a date column has no times
        c: st.column_config.DateColumn(c, format="YYYY-MM-DD") for c in profiling.columns_of(df, profiling.DATETIME)
        if (df[c].dropna() == df[c].dropna().dt.normalize()).all()
    }
    config = whole_days | options.pop("column_config", {})
    st.dataframe(df.head(limit), hide_index=True, width="stretch", column_config=config, **options)
    if len(df) > limit:
        st.caption(f"Showing the first {limit:,} of {len(df):,} rows. Exports contain all of them.")


def plot(figure, key: str) -> None:
    st.plotly_chart(figure, key=key, theme=None, config={"displaylogo": False, "toImageButtonOptions": {"scale": 2}})


def draw(spec: ChartSpec, df: pd.DataFrame, key: str, data_table: bool = True) -> None:
    """Draw a chart with its notes and the table behind it."""
    with guard():
        result = charts.build(spec, df, state.cleaned())
        plot(result.figure, key)
        for note in result.notes:
            st.caption(note)
        if data_table:
            with st.expander("Data behind this chart"):
                table(result.data, 500)
                st.download_button("Download as CSV", result.data.to_csv(index=False).encode("utf-8-sig"),
                                   f"{spec.kind}_data.csv", "text/csv", key=f"{key}_csv")
