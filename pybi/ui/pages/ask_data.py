"""Page: a chat that answers from the filtered records and shows its method."""

from __future__ import annotations

import streamlit as st

from pybi.core import assistant
from pybi.core.assistant import Answer
from pybi.core.profiling import BOOLEAN, CATEGORICAL, NUMERIC, columns_of, quality_warnings
from pybi.ui import state
from pybi.ui.components import draw, header, table


def render() -> None:
    header("Ask Data", "Ask in plain words. Answers are calculated on this computer, and unclear questions are declined.")
    data, chat = state.filtered(), state.get("chat")
    question = st.chat_input("For example: average <number> by <group>")
    for column, idea in zip(st.columns(4), _ideas()):
        if column.button(idea, width="stretch", key=f"idea_{idea}"):
            question = idea
    if question:
        chat.append((question, assistant.answer(question, data), state.version(), tuple(state.get("report").filters)))
    for i, (asked, reply, version, filters) in enumerate(chat):
        st.chat_message("user").write(asked)
        with st.chat_message("assistant", avatar=":material/insights:"):
            current = version == state.version() and filters == tuple(state.get("report").filters)
            _show(reply, i, current)
    if chat and st.button("Clear the conversation", type="tertiary"):
        chat.clear()
        st.rerun()


def _ideas() -> list[str]:
    """Example questions that use real column names of this dataset."""
    df = state.cleaned()
    identifiers = {w.column for w in quality_warnings(df) if "identifier" in w.message}
    numbers = [c for c in columns_of(df, NUMERIC) if c not in identifiers]
    groups = [c for c in columns_of(df, CATEGORICAL, BOOLEAN) if 2 <= df[c].nunique() <= 20]
    ideas = ["insights", "missing values"]
    if numbers and groups:
        ideas += [f"average {numbers[0]} by {groups[0]}", f"top 3 {groups[0]} by total {numbers[-1]}"]
    return ideas


def _show(reply: Answer, number: int, current: bool) -> None:
    st.markdown(reply.text)
    if reply.table is not None:
        table(reply.table, 50)
    if reply.chart is not None and current:
        draw(reply.chart, state.filtered(), f"chat_chart_{number}", data_table=False)
    if reply.how:
        st.caption(f"How: {reply.how}." + ("" if current else " The data or filters have changed since this answer."))
