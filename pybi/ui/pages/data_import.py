"""Page: load a file, check how it was read, then use it."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from pybi.core import loader
from pybi.core.loader import DELIMITERS, SUPPORTED, TEXT_FORMATS, Dataset, LoadOptions
from pybi.core.profiling import schema
from pybi.ui import state
from pybi.ui.components import guard, header, table

SAMPLE_FOLDER = Path(__file__).parents[3] / "sample_data"
SAMPLES = {"Sales (CSV)": "sales.csv", "Education (Excel)": "education.xlsx", "Industrial sensors (CSV)": "sensors.csv"}


@st.cache_resource(show_spinner="Reading the file…", max_entries=5)
def _load(name: str, data: bytes, options: LoadOptions) -> Dataset:
    return loader.load(name, data, options)


def render() -> None:
    header("Data Import", "Load a table, check how each column was read, then start working with it.", needs_data=False)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Your file")
        uploaded = st.file_uploader("Choose a file", type=SUPPORTED, help="Your data stays on this computer.")
    with right:
        st.subheader("Or a sample")
        st.caption("Synthetic data with deliberate defects, useful for a demonstration.")
        for label, filename in SAMPLES.items():
            if st.button(label, key=f"sample_{filename}", width="stretch"):
                with guard():
                    _use(_load(filename, (SAMPLE_FOLDER / filename).read_bytes(), LoadOptions()))
    if uploaded is not None:
        with guard():
            _review(uploaded.name, uploaded.getvalue())
    elif state.dataset() is not None:
        _describe(state.dataset())


def _review(name: str, data: bytes) -> None:
    """Preview the file with the current reading options."""
    options = _options(name, data)
    candidate = _load(name, data, options)
    current = state.dataset()
    if current is not None and current.id == candidate.id:
        st.success(f"You are working with {name}.")
    else:
        if current is not None:
            st.warning(f"This will replace {current.name}. Charts, KPIs and filters that do not fit will be removed and listed.")
        if st.button("Use this dataset", type="primary", icon=":material/check:"):
            _use(candidate)
    _describe(candidate)


def _options(name: str, data: bytes) -> LoadOptions:
    sheets = loader.list_tables(name, data)
    sheet = st.selectbox("Sheet or table", sheets) if len(sheets) > 1 else None
    if loader.extension(name) not in TEXT_FORMATS:
        return LoadOptions(sheet=sheet)
    with st.expander("Reading options"):
        a, b, c = st.columns(3)
        delimiter = a.selectbox("Separator", list(DELIMITERS))
        decimal = b.selectbox("Decimal mark", ["auto", ".", ","], help="Choose it if a column was reported as ambiguous.")
        order = c.selectbox("Date order", ["auto", "day", "month"], help="Which number comes first in 03/04/2024?")
        markers = st.text_input("Text that means 'missing' (separated by |)", "|".join(loader.DEFAULT_MISSING),
                                help="An empty cell always counts as missing.")
    missing = tuple(dict.fromkeys(["", *(m.strip() for m in markers.split("|"))]))
    return LoadOptions(DELIMITERS[delimiter], decimal, order, missing, sheet)


def _use(dataset: Dataset) -> None:
    removed = state.replace_dataset(dataset)
    state.flash("success", f"{dataset.name} is ready: {len(dataset.df):,} rows and {dataset.df.shape[1]} columns.")
    if removed:
        state.flash("warning", "Removed because they do not fit this dataset:\n" + "\n".join(f"- {r}" for r in removed))
    st.rerun()


def _describe(dataset: Dataset) -> None:
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(dataset.df):,}")
    b.metric("Columns", dataset.df.shape[1])
    c.metric("File size", f"{dataset.size_bytes / 1024:,.0f} KB")
    if dataset.notes:
        with st.container(border=True):
            st.markdown(f"**Reading notes ({len(dataset.notes)})**")
            for note in dataset.notes:
                st.markdown(f"- {note}")
    st.subheader("Preview")
    table(dataset.df, 100)
    st.subheader("Detected types")
    types = schema(dataset.df)
    table(pd.DataFrame({"Column": list(types), "Type": list(types.values())}))
    st.caption("To correct a type, use **Types** in Data Cleaning. The original is always kept.")
