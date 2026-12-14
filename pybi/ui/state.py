"""Everything the app remembers between clicks, in one place.

Six things stay separate: the imported dataset, the recipe (which gives the
cleaned dataset), filters, KPIs, charts (these three live in the report), and
the trained models.
"""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from pybi.core import cleaning, filters, report
from pybi.core.cleaning import Step
from pybi.core.loader import Dataset
from pybi.core.profiling import schema
from pybi.core.report import Report
from pybi.errors import PyBIError
from pybi.ml.training import TrainingRun

_DEFAULTS = {"dataset": None, "recipe": [], "report": None, "runs": [], "chat": [], "revision": 0, "cleaned": None, "flash": []}


def get(name: str):
    if name not in st.session_state:
        default = Report() if name == "report" else _DEFAULTS[name]
        st.session_state[name] = list(default) if isinstance(default, list) else default
    return st.session_state[name]


def put(name: str, value) -> None:
    st.session_state[name] = value


def flash(kind: str, message: str) -> None:
    """Queue a message that survives the next page refresh."""
    get("flash").append((kind, message))


def refresh_widgets() -> None:
    """Give widgets new keys so that they show the stored values again."""
    put("revision", get("revision") + 1)


# ----------------------------------------------------------------------- data
def dataset() -> Dataset | None:
    return get("dataset")


def replace_dataset(new: Dataset) -> list[str]:
    """Switch dataset, keep what still works, and list what was removed."""
    removed = []
    if dataset() is not None:
        if get("recipe"):
            removed.append(f"The cleaning recipe ({len(get('recipe'))} step(s)) belonged to the previous dataset.")
        if get("runs"):
            removed.append(f"{len(get('runs'))} trained model(s) belonged to the previous dataset.")
    kept, gone = report.keep_compatible(get("report"), new.df)
    put("dataset", new)
    put("recipe", [])
    put("report", kept)
    put("runs", [])
    put("chat", [])
    put("cleaned", None)
    refresh_widgets()
    return removed + gone


def version() -> str:
    """Identity of the cleaned data: same file and same recipe give the same version."""
    recipe = cleaning.recipe_to_json(get("recipe"))
    return hashlib.sha256((dataset().id + recipe).encode()).hexdigest()[:16]


def cleaned() -> pd.DataFrame:
    return _replayed()[0]


def history() -> list[cleaning.StepResult]:
    return _replayed()[1]


def _replayed():
    """Replay the recipe only when the dataset or the recipe has changed."""
    stored = get("cleaned")
    if stored is None or stored[0] != version():
        stored = (version(), *cleaning.replay(dataset().df, get("recipe")))
        put("cleaned", stored)
    return stored[1], stored[2]


def set_recipe(steps: list[Step]) -> None:
    """Accept a recipe only if it runs from start to end."""
    cleaning.replay(dataset().df, steps)
    put("recipe", steps)
    refresh_widgets()


def filtered() -> pd.DataFrame:
    """Cleaned rows that pass the filters. Filters that no longer fit are dropped."""
    df, kept = cleaned(), []
    columns = schema(df)
    for f in get("report").filters:
        issue = filters.problem(f, columns)
        if issue:
            flash("warning", f"{issue} It was removed.")
        else:
            kept.append(f)
    get("report").filters = kept
    return filters.apply(df, kept)


# --------------------------------------------------------------------- models
def training_data() -> tuple[pd.DataFrame, list[str]]:
    """Cleaned data for ML, without steps that learn from every row.

    Filling gaps with a mean, or cutting outliers with quartiles, uses future
    test rows. The training pipeline does this work on training rows instead.
    """
    recipe = get("recipe")
    safe = [s for s in recipe if not cleaning.leaks_into_test(s)]
    if len(safe) == len(recipe):
        return cleaned(), []
    skipped = [r.description for s, r in zip(recipe, history()) if cleaning.leaks_into_test(s)]
    try:
        return cleaning.replay(dataset().df, safe)[0], skipped
    except PyBIError as exc:
        raise PyBIError(
            "Some cleaning steps must be skipped to keep the test fair, but later steps depend on them. "
            f"Reorder or remove steps in Data Cleaning. Details: {exc}"
        ) from exc


def add_run(run: TrainingRun) -> None:
    get("runs").append((version(), run))
    del get("runs")[:-15]  # keep the 15 latest
