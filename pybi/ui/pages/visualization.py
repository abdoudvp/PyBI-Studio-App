"""Page: explore the data with one chart at a time."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import streamlit as st

from pybi.core import charts
from pybi.core.charts import ChartSpec
from pybi.core.profiling import schema
from pybi.ui import chart_editor, state
from pybi.ui.components import draw, header


def render() -> None:
    header("Visualization", "Build a chart, then add it to your report.")
    df = state.cleaned()
    suggested = _suggestions()
    if st.session_state.get("draft_version") != state.version():  # new data: start from the first idea
        st.session_state.draft = suggested[0] if suggested else ChartSpec("bar")
        st.session_state.draft_version = state.version()
    if suggested:
        st.caption("Ideas based on your column types")
        for column, spec in zip(st.columns(len(suggested)), suggested):
            if column.button(spec.kind.capitalize(), help=charts.default_title(spec), key=f"idea_{spec.id}", width="stretch"):
                st.session_state.draft = replace(spec, id=uuid4().hex[:8])
                st.rerun()
    settings, canvas = st.columns([1, 2], gap="large")
    draft = st.session_state.draft
    with settings:
        spec = chart_editor.edit(df, draft, f"draft_{draft.id}")
    with canvas:
        use_filters = bool(state.get("report").filters) and st.checkbox("Apply the dashboard filters", True)
        with st.container(border=True):
            draw(spec, state.filtered() if use_filters else df, "draft_chart")
        if st.button("Add to report", type="primary", icon=":material/add:", disabled=bool(charts.problems(spec, schema(df)))):
            state.get("report").charts.append(replace(spec, id=uuid4().hex[:8]))
            st.toast(f"Added. The report now has {len(state.get('report').charts)} chart(s).")


def _suggestions() -> list[ChartSpec]:
    """Computed once per version of the data, so button identities stay stable."""
    stored = st.session_state.get("suggestions")
    if stored is None or stored[0] != state.version():
        stored = (state.version(), charts.suggest(state.cleaned()))
        st.session_state.suggestions = stored
    return stored[1]
