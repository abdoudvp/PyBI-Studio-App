"""Page: build a cleaning recipe, one previewed step at a time."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from pybi.core import cleaning, parsing
from pybi.core.cleaning import DATE_PARTS, IMPUTE_STRATEGIES, OPERATORS, Step
from pybi.core.profiling import CATEGORICAL, DATETIME, NUMERIC, TYPES, columns_of, schema
from pybi.ui import state
from pybi.ui.components import csv_bytes, guard, header, profile, table


def render() -> None:
    header("Data Cleaning", "Each step is previewed, can be removed later, and never touches the original file.")
    df, revision = state.cleaned(), state.get("revision")
    tabs = st.tabs(["Missing values", "Duplicates", "Types", "Text and values", "Outliers and ranges", "Columns"])
    forms = (_missing, _duplicates, _types, _text, _outliers, _columns)
    for tab, form in zip(tabs, forms):
        with tab, guard():
            step = form(df, f"{form.__name__}_{revision}")
            if step is not None:
                _preview(df, step, f"{form.__name__}_{revision}")
    st.divider()
    _recipe()
    _comparison()
    _exports(df)


def _preview(df: pd.DataFrame, step: Step, key: str) -> None:
    """Show the effect of a step before it is applied."""
    after, result = cleaning.apply_step(df, step)
    if after.equals(df):
        st.info("This step changes nothing in the current data.")
        return
    with st.container(border=True):
        st.markdown(f"**Preview.** {result.description}")
        a, b, c = st.columns(3)
        a.metric("Rows", f"{result.rows_after:,}", f"{result.rows_after - result.rows_before:,}" if result.rows_after != result.rows_before else None, delta_color="off")
        change = result.missing_after - result.missing_before
        b.metric("Missing cells", f"{result.missing_after:,}", f"{change:,}" if change else None, delta_color="inverse")
        c.metric("Columns", after.shape[1], after.shape[1] - df.shape[1] or None, delta_color="off")
        if st.button("Apply this step", type="primary", key=f"apply_{key}"):
            state.set_recipe([*state.get("recipe"), step])
            state.flash("success", f"Applied: {result.description}")
            st.rerun()


# ----------------------------------------------------------------------- forms
def _missing(df: pd.DataFrame, key: str) -> Step | None:
    gaps = df.isna().sum()
    gaps = gaps[gaps > 0]
    if gaps.empty:
        st.success("There are no missing values.")
        return None
    st.caption("Missing now: " + ", ".join(f"{c} ({n:,})" for c, n in gaps.items()))
    a, b = st.columns([2, 1])
    columns = a.multiselect("Columns", list(gaps.index), key=f"{key}_columns")
    action = b.selectbox("Action", ["delete rows", *IMPUTE_STRATEGIES], key=f"{key}_action",
                         help="Filling invents plausible values. Deleting loses rows. Leaving gaps is also a valid choice.")
    if action == "delete rows":
        how = st.radio("Delete a row when", ["any", "all"], horizontal=True, key=f"{key}_how",
                       format_func=lambda h: f"{h} of these columns {'is' if h == 'any' else 'are'} missing")
        return Step("drop_missing", {"columns": columns, "how": how}) if columns else None
    params = {"columns": columns, "strategy": action}
    if action == "constant":
        params["value"] = st.text_input("Value to fill with", key=f"{key}_value")
        if not params["value"]:
            return None
    if columns and cleaning.leaks_into_test(Step("impute", params)):
        st.caption("Machine Learning Studio skips this step and fills gaps from the training rows only, to keep the test fair.")
    return Step("impute", params) if columns else None


def _duplicates(df: pd.DataFrame, key: str) -> Step | None:
    columns = st.multiselect("Compare on (empty = all columns)", list(df.columns), key=f"{key}_columns")
    keep = st.radio("Keep", ["first", "last"], horizontal=True, key=f"{key}_keep")
    repeated = df.duplicated(subset=columns or None, keep=False)
    if not repeated.any():
        st.success("There are no duplicate rows with this comparison.")
        return None
    st.caption(f"{int(repeated.sum()):,} rows belong to a group of duplicates:")
    table(df[repeated].sort_values(columns or list(df.columns), key=lambda s: s.astype(str)), 50)
    return Step("drop_duplicates", {"columns": columns, "keep": keep})


def _types(df: pd.DataFrame, key: str) -> Step | None:
    kinds = schema(df)
    a, b = st.columns(2)
    column = a.selectbox("Column", list(df.columns), format_func=lambda c: f"{c} (now {kinds[c]})", key=f"{key}_column")
    target = b.selectbox("New type", [t for t in TYPES if t != kinds[column]], key=f"{key}_target")
    params = {"column": column, "target": target}
    if target == NUMERIC and kinds[column] == CATEGORICAL:
        params["decimal"] = st.radio("Decimal mark", [".", ","], horizontal=True, key=f"{key}_decimal")
    if target == DATETIME:
        params["date_order"] = st.radio("In 03/04/2024, the first number is the", ["day", "month"], horizontal=True, key=f"{key}_order")
    converted, invalid = cleaning.try_convert(df[column], target, params.get("decimal", "."), params.get("date_order", "day"))
    if len(invalid):
        st.warning(f"{int(invalid.sum()):,} value(s) do not fit the type {target}:")
        table(invalid.rename_axis("Value").reset_index(name="Rows"), 50)
        if converted.notna().sum() == 0:
            return None
        params["allow_invalid"] = st.checkbox("Turn these values into missing", key=f"{key}_invalid")
        if not params["allow_invalid"]:
            return None
    return Step("convert_type", params)


def _text(df: pd.DataFrame, key: str) -> Step | None:
    mode = st.radio("Action", ["Tidy text", "Replace a value"], horizontal=True, key=f"{key}_mode")
    if mode == "Tidy text":
        a, b = st.columns([2, 1])
        columns = a.multiselect("Text columns", columns_of(df, CATEGORICAL), key=f"{key}_columns")
        case = b.selectbox("Letters", ["keep", "lower", "upper", "title"], key=f"{key}_case")
        st.caption("Extra spaces are always removed.")
        return Step("tidy_text", {"columns": columns, "case": case}) if columns else None
    a, b, c = st.columns(3)
    column = a.selectbox("Column", list(df.columns), key=f"{key}_column")
    values = parsing.as_text(df[column]).dropna().value_counts().head(500)
    if values.empty:
        return None
    old = b.selectbox("Value", list(values.index), format_func=lambda v: f"{v} ({values[v]:,})", key=f"{key}_old_{column}")
    new = c.text_input("Replace with (empty = missing)", key=f"{key}_new")
    return Step("replace_value", {"column": column, "old": old, "new": new})


def _outliers(df: pd.DataFrame, key: str) -> Step | None:
    numbers = columns_of(df, NUMERIC)
    if not numbers:
        st.info("There are no numeric columns.")
        return None
    mode = st.radio("Method", ["Known valid range", "Statistical rule (IQR)"], horizontal=True, key=f"{key}_mode",
                    help="An outlier is not always an error. Prefer a known valid range when you have one.")
    if mode == "Known valid range":
        a, b, c = st.columns(3)
        column = a.selectbox("Column", numbers, key=f"{key}_column")
        present = df[column].dropna()
        if present.empty:
            return None
        low = b.number_input("Minimum", value=float(present.min()), key=f"{key}_low_{column}", format="%.6g")
        high = c.number_input("Maximum", value=float(present.max()), key=f"{key}_high_{column}", format="%.6g")
        keep = st.checkbox("Keep rows where the value is missing", True, key=f"{key}_keep")
        return Step("keep_range", {"column": column, "low": low, "high": high, "keep_missing": keep})
    a, b, c = st.columns([2, 1, 1])
    columns = a.multiselect("Columns", numbers, key=f"{key}_columns")
    method = b.selectbox("Action", ["clip", "remove"], key=f"{key}_method", help="clip moves extreme values to the limit; remove deletes the rows.")
    k = c.number_input("Distance (× IQR)", 0.5, 5.0, 1.5, 0.5, key=f"{key}_k")
    return Step("outliers", {"columns": columns, "method": method, "k": k}) if columns else None


def _columns(df: pd.DataFrame, key: str) -> Step | None:
    mode = st.radio("Action", ["Drop", "Rename", "Calculate", "Extract from a date"], horizontal=True, key=f"{key}_mode")
    if mode == "Drop":
        columns = st.multiselect("Columns to drop", list(df.columns), key=f"{key}_drop")
        return Step("drop_columns", {"columns": columns}) if columns else None
    if mode == "Rename":
        a, b = st.columns(2)
        column, name = a.selectbox("Column", list(df.columns), key=f"{key}_old"), b.text_input("New name", key=f"{key}_new")
        return Step("rename_column", {"column": column, "new_name": name}) if name.strip() else None
    if mode == "Extract from a date":
        dates = columns_of(df, DATETIME)
        if not dates:
            st.info("There are no date columns. Convert one in **Types** first.")
            return None
        a, b = st.columns(2)
        return Step("date_part", {"column": a.selectbox("Date", dates, key=f"{key}_date"), "part": b.selectbox("Part", DATE_PARTS, key=f"{key}_part")})
    numbers = columns_of(df, NUMERIC)
    if not numbers:
        st.info("There are no numeric columns.")
        return None
    a, b, c, d = st.columns([2, 1, 2, 2])
    left, operator = a.selectbox("First column", numbers, key=f"{key}_left"), b.selectbox("Operation", OPERATORS, key=f"{key}_operator")
    right = c.selectbox("Second column", ["(a number)", *numbers], index=1, key=f"{key}_right")
    params = {"left": left, "operator": operator}
    if right == "(a number)":
        params["right_value"] = d.number_input("Number", value=1.0, key=f"{key}_number")
    else:
        params["right_column"] = right
    name = st.text_input("Name of the new column", key=f"{key}_name")
    return Step("calculate", {"new_name": name, **params}) if name.strip() else None


# ---------------------------------------------------------------------- recipe
def _recipe() -> None:
    st.subheader("Recipe")
    steps, results = state.get("recipe"), state.history()
    if not steps:
        st.caption("No steps yet. The cleaned data is identical to the original.")
    for i, result in enumerate(results):
        text, effect, button = st.columns([6, 3, 1], vertical_alignment="center")
        text.markdown(f"**{i + 1}.** {result.description}")
        effect.caption(f"Rows {result.rows_before:,} to {result.rows_after:,}, missing {result.missing_before:,} to {result.missing_after:,}")
        if button.button("Remove", key=f"remove_step_{i}", icon=":material/delete:", help="Remove this step and replay the others", type="tertiary"):
            with guard():
                state.set_recipe(steps[:i] + steps[i + 1:])
                state.flash("success", f"Step {i + 1} was removed and the others were replayed.")
                st.rerun()
    if len(steps) > 1 and st.button("Start again from the original"):
        state.set_recipe([])
        st.rerun()
    with st.expander("Load a saved recipe"):
        uploaded = st.file_uploader("Recipe file (.json)", type="json", key=f"recipe_{state.get('revision')}")
        if uploaded and st.button("Replace the current recipe"):
            with guard():
                state.set_recipe(cleaning.recipe_from_json(uploaded.getvalue()))
                state.flash("success", "The recipe was loaded and replayed.")
                st.rerun()


def _comparison() -> None:
    st.subheader("Before and after")
    before = profile(state.dataset().id, state.dataset().df)["health"]
    after = profile(state.version(), state.cleaned())["health"]
    for column, label, attribute in zip(st.columns(4), ("Health score", "Completeness", "Uniqueness", "Consistency"),
                                        ("score", "completeness", "uniqueness", "consistency")):
        old, new = getattr(before, attribute), getattr(after, attribute)
        column.metric(label, f"{new:.1f}", f"{new - old:+.1f}" if abs(new - old) >= 0.05 else None, help=f"Original: {old:.1f}")


def _exports(df: pd.DataFrame) -> None:
    with st.expander("Table after cleaning"):
        table(df, 200)
    name = state.dataset().name.rsplit(".", 1)[0]
    a, b, _ = st.columns([1, 1, 2])
    a.download_button("Download cleaned data (CSV)", csv_bytes(state.version(), df), f"{name}_cleaned.csv", "text/csv", width="stretch")
    b.download_button("Download recipe (JSON)", cleaning.recipe_to_json(state.get("recipe")), f"{name}_recipe.json", "application/json", width="stretch")
