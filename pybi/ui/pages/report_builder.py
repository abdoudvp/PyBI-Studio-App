"""Page: arrange charts into a report, save it, reload it, export it."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import streamlit as st

from pybi.core import charts, report
from pybi.core.profiling import schema
from pybi.ui import chart_editor, state
from pybi.ui.components import csv_bytes, draw, guard, header, lineage_text


def render() -> None:
    header("Report Builder", "Arrange, save and share your charts. KPIs and filters come from the dashboard.")
    current, revision = state.get("report"), state.get("revision")
    a, b = st.columns([3, 1])
    current.title = a.text_input("Report title", current.title, key=f"title_{revision}")
    current.layout_columns = b.segmented_control("Charts per row", [1, 2, 3], default=current.layout_columns, key=f"layout_{revision}") or current.layout_columns
    current.description = st.text_area("Description", current.description, key=f"description_{revision}", height=80)
    _files()
    st.divider()
    if not current.charts:
        st.info("The report has no chart yet. Create one in **Visualization** and choose **Add to report**.")
    data = state.filtered()
    grid = st.columns(current.layout_columns)
    for i, spec in enumerate(list(current.charts)):
        with grid[i % current.layout_columns], st.container(border=True):
            _card(i, spec, data)


def _files() -> None:
    current, full = state.get("report"), state.cleaned()
    content = report.to_json(current, state.dataset().name, schema(full))
    signature = state.version() + content
    save, load, export, data = st.columns(4)
    name = "".join(c if c.isalnum() else "_" for c in current.title).strip("_") or "report"
    save.download_button("Save report (JSON)", content, f"{name}.json",
                         "application/json", width="stretch", icon=":material/save:", help="Layout and settings only. It holds no data rows, but filter values are included.")
    with load.popover("Load report", icon=":material/folder_open:", width="stretch"):
        uploaded = st.file_uploader("Report file", type="json", key=f"report_file_{state.get('revision')}")
        if uploaded and st.button("Load and replace the current report", type="primary"):
            with guard():
                _load(uploaded.getvalue())
    if export.button("Prepare web page", icon=":material/language:", width="stretch", help="One HTML file that opens offline in any browser"):
        with guard(), st.spinner("Building the page…"):
            page = report.to_html(current, state.filtered(), full, state.dataset().name, lineage_text())
            st.session_state.html_report = (signature, page)
    stored = st.session_state.get("html_report")
    if stored and stored[0] == signature:  # hidden as soon as the report or data changes
        export.download_button("Download web page", stored[1], f"{name}.html", "text/html", type="primary", width="stretch")
    data.download_button("Filtered data (CSV)", csv_bytes(f"{state.version()}{current.filters}", state.filtered()),
                         f"{name}_data.csv", "text/csv", width="stretch", icon=":material/table:")


def _load(content: bytes) -> None:
    loaded, skipped = report.from_json(content)
    kept, removed = report.keep_compatible(loaded, state.cleaned())
    state.put("report", kept)
    st.session_state.filter_columns = []
    state.refresh_widgets()
    state.flash("success", f"Report loaded: {len(kept.charts)} chart(s), {len(kept.kpis)} KPI(s), {len(kept.filters)} filter(s).")
    if skipped or removed:
        state.flash("warning", "Not restored:\n" + "\n".join(f"- {p}" for p in [*skipped, *removed]))
    st.rerun()


def _card(i: int, spec: charts.ChartSpec, data) -> None:
    items = state.get("report").charts
    draw(spec, data, f"report_{spec.id}")
    up, down, copy, delete = st.columns(4)
    if up.button("", icon=":material/arrow_back:", help="Move earlier", key=f"up_{spec.id}", disabled=i == 0, width="stretch"):
        items[i - 1], items[i] = items[i], items[i - 1]
        st.rerun()
    if down.button("", icon=":material/arrow_forward:", help="Move later", key=f"down_{spec.id}", disabled=i == len(items) - 1, width="stretch"):
        items[i + 1], items[i] = items[i], items[i + 1]
        st.rerun()
    if copy.button("", icon=":material/content_copy:", help="Duplicate", key=f"copy_{spec.id}", width="stretch"):
        items.insert(i + 1, replace(spec, id=uuid4().hex[:8]))
        st.rerun()
    if delete.button("", icon=":material/delete:", help="Remove", key=f"delete_{spec.id}", width="stretch"):
        items.pop(i)
        st.rerun()
    with st.expander("Edit"):
        edited = chart_editor.edit(state.cleaned(), spec, f"edit_{spec.id}")
        issues = charts.problems(edited, schema(state.cleaned()))
        for issue in issues:
            st.error(issue)
        if st.button("Save changes", key=f"save_{spec.id}", type="primary", disabled=bool(issues)):
            items[i] = replace(edited, id=uuid4().hex[:8])  # a new id resets the form
            st.rerun()
