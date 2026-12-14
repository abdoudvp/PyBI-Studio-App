"""Page: choose a task, train a model, and judge it on rows it has never seen."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st

from pybi.core import parsing
from pybi.core.profiling import CATEGORICAL, DATETIME, NUMERIC, columns_of, quality_warnings, schema
from pybi.ml import plots, training
from pybi.ml.evaluation import MEANING, beats_baseline, per_class_table
from pybi.ml.models import CLASSIFICATION, MODELS, REGRESSION, Param, models_for
from pybi.ml.training import TrainingConfig, TrainingRun
from pybi.ui import state
from pybi.ui.components import guard, header, plot, table


def render() -> None:
    header("Machine Learning Studio", "Predict a number (regression) or a category (classification).")
    with st.container(), guard():  # one fixed block, so the result tabs below keep their place
        df, skipped = state.training_data()
        st.caption(f"Training uses the {len(df):,} cleaned rows. Dashboard filters do not apply here.")
        if skipped:
            st.info("These cleaning steps are skipped here because they learn from all rows, including the test rows. "
                    "The model fills gaps using training rows only.\n" + "\n".join(f"- {s}" for s in skipped))
        config = _configure(df)
        if config is not None and st.button("Train the model", type="primary", icon=":material/play_arrow:"):
            with st.spinner("Training…"):
                state.add_run(training.train(df, config))
                st.session_state.pop("selected_run", None)  # show the newest result
    _results()


# --------------------------------------------------------------- configuration
def _configure(df: pd.DataFrame) -> TrainingConfig | None:
    columns, key = schema(df), f"ml_{state.version()}"
    data, model_side = st.columns(2, gap="large")
    with data:
        st.subheader("What to predict")
        targets = [c for c, t in columns.items() if t != DATETIME]
        if not targets:
            st.warning("There is no column that can be predicted.")
            return None
        target = st.selectbox("Target", targets, index=len(targets) - 1, key=f"{key}_target")
        suggested = training.suggest_task(df[target])
        task = st.radio("Task", [REGRESSION, CLASSIFICATION], [REGRESSION, CLASSIFICATION].index(suggested), horizontal=True, key=f"{key}_task_{target}",
                        captions=["Predict a number, such as a price", "Predict a category, such as pass or fail"])
        predictors = _predictors(df, columns, target, key)
        positive = None
        classes = sorted(parsing.as_text(df[target]).dropna().unique()) if task == CLASSIFICATION else []
        if len(classes) == 2:
            positive = st.selectbox("Positive class", classes, 1, key=f"{key}_positive_{target}", help="The class you want to detect. Precision, recall and F1 describe this class.")
    with model_side:
        st.subheader("How to learn it")
        model = st.selectbox("Algorithm", models_for(task), key=f"{key}_model_{task}")
        info = MODELS[model]
        st.caption(info.summary)
        params = {p.name: _parameter(p, f"{key}_{model}") for p in info.params}
        st.caption(f"Training cost grows with {info.complexity} (n = rows, p = columns after encoding).")
    with st.expander("Test set and validation"):
        a, b, c = st.columns(3)
        share = a.slider("Share of rows kept for the test", 10, 50, 20, 5, format="%d%%", key=f"{key}_share",
                         help="These rows are hidden during training and used once to measure quality. More test rows give a steadier measure but leave fewer to learn from.")
        seed = b.number_input("Random seed", 0, 99999, 42, key=f"{key}_seed", help="The same seed gives the same split and the same result.")
        folds = c.selectbox("Cross-validation", [0, 3, 5], key=f"{key}_folds", format_func=lambda n: "off" if n == 0 else f"{n} folds", help="Repeats training on parts of the training set to see how steady the score is.")
        times = [x for x, t in columns.items() if t == DATETIME] + [x for x, t in columns.items() if t == NUMERIC and x != target]
        dated = bool(columns_of(df, DATETIME))
        split = st.radio("Split", ["random", "chronological"], 0, horizontal=True, key=f"{key}_split")
        time_column = st.selectbox("Time column", times, key=f"{key}_time") if split == "chronological" and times else None
        if dated and split == "random":
            st.caption("This dataset has dates. If you want to predict the future, choose the chronological split: a random one lets the model see rows from after the test moment.")
        tune = st.checkbox("Search for better settings automatically", key=f"{key}_tune", disabled=not info.grid, help="Tries several settings with cross-validation on the training set. Slower.")
    if info.name.startswith("Support Vector") and len(df) > training.SVC_SLOW_ROWS:
        st.warning(f"SVC on {len(df):,} rows can take many minutes.")
    return TrainingConfig(task, target, tuple(predictors), model, params, share / 100, split, time_column, int(seed), folds, bool(tune and info.grid), positive)


def _predictors(df: pd.DataFrame, columns: dict[str, str], target: str, key: str) -> list[str]:
    """Pre-select useful columns and leave out identifiers and labels."""
    allowed = [c for c, t in columns.items() if c != target and t != DATETIME]
    poor = {w.column for w in quality_warnings(df) if "identifier" in w.message or "single value" in w.message or "empty" in w.message}
    poor |= {c for c in allowed if columns[c] == CATEGORICAL and df[c].nunique() > training.MAX_CATEGORIES}
    chosen = st.multiselect("Predictors", allowed, [c for c in allowed if c not in poor], key=f"{key}_predictors_{target}",
                            help="Only choose what would be known before the target. Dates must first become month or weekday in Data Cleaning.")
    left_out = [c for c in allowed if c in poor]
    if left_out:
        st.caption(f"Not pre-selected (identifier, constant or too many categories): {', '.join(left_out)}")
    return chosen


def _parameter(p: Param, key: str):
    name = f"{key}_{p.name}"
    if p.options:
        return st.selectbox(p.label, p.options, p.options.index(p.default), key=name, help=p.help)
    if isinstance(p.default, int):
        return st.slider(p.label, int(p.low), int(p.high), p.default, key=name, help=p.help)
    return st.number_input(p.label, p.low, p.high, p.default, format="%.4g", key=name, help=p.help)


# --------------------------------------------------------------------- results
def _results() -> None:
    runs = state.get("runs")
    if not runs:
        return
    st.divider()
    numbers = list(range(len(runs)))[::-1]
    pick = st.selectbox("Result", numbers, key="selected_run", format_func=lambda i: f"{i + 1}. {runs[i][1].config.model}: {runs[i][1].config.target}")
    version, run = runs[pick]
    if version != state.version():
        st.container().warning("The cleaning recipe has changed since this model was trained. Train it again before using it.")
    with st.container():
        for note in run.notes:
            st.caption(f":material/info: {note}")
    tabs = st.tabs(["Quality", "Diagnostics", "Importance", "What if", "Predictions", "Compare"])
    for tab, show in zip(tabs, (_quality, _diagnostics, _importance, _what_if, _predictions)):
        with tab, guard():
            show(run, pick)
    with tabs[5]:
        _compare(runs, run)


def _text(value: float) -> str:
    return "undefined" if math.isnan(value) else f"{value:,.4g}" if abs(value) >= 1 else f"{value:.3f}"


def _quality(run: TrainingRun, pick: int) -> None:
    total = len(run.x_train) + len(run.x_test)
    st.markdown(f"Measured on **{len(run.x_test):,} held-out rows** ({len(run.x_test) / total:.0%}). The model learned from the other {len(run.x_train):,}.")
    if run.positive:
        st.caption(f"Positive class: {run.positive}. Precision, recall and F1 describe this class.")
    elif run.classes:
        st.caption("Precision, recall and F1 are plain averages over the classes (macro average).")
    verdict = beats_baseline(run.metrics, run.baseline)
    if not verdict:
        st.warning("This model is no better than the naive rule, so its predictions are not useful yet. "
                   "Try other predictors, another algorithm or balanced class weights.", icon=":material/warning:")
    items = list(run.metrics.items())
    for start in range(0, len(items), 3):
        for column, (name, value) in zip(st.columns(3), items[start:start + 3]):
            column.metric(name, _text(value), help=MEANING[name])
            column.caption(f"Naive rule: {_text(run.baseline[name])}")
    naive = "always predicts the training average" if run.config.task == REGRESSION else "always predicts the most common class"
    st.caption(f"The naive rule {naive}. Lower is better for MAE and RMSE; higher is better for the others.")
    if run.cv_scores is not None:
        name = training.scoring_name(run.config.task)[1]
        st.markdown(f"Cross-validation on the training set: {name} = **{run.cv_scores.mean():.3f}** ± {run.cv_scores.std(ddof=1):.3f} over {len(run.cv_scores)} folds.")
    if run.best_params:
        st.markdown("Settings found by the search: " + ", ".join(f"{k} = {v}" for k, v in run.best_params.items()))
    per_thousand = 1e6 * run.predict_seconds / len(run.x_test)
    st.caption(f"Training took {run.fit_seconds * 1000:,.0f} ms. Predicting takes about {per_thousand:,.1f} ms per 1,000 rows.")
    with st.expander("What these metrics mean"):
        for name in run.metrics:
            st.markdown(f"- **{name}**: {MEANING[name]}")


def _diagnostics(run: TrainingRun, pick: int) -> None:
    left, right = st.columns(2)
    if run.config.task == REGRESSION:
        with left:
            plot(plots.actual_vs_predicted(run), f"actual_{pick}")
        with right:
            plot(plots.residuals(run), f"residuals_{pick}")
        return
    with left:
        plot(plots.confusion(run), f"confusion_{pick}")
    with right:
        if run.roc:
            plot(plots.roc(run), f"roc_{pick}")
        else:
            st.caption("A ROC curve needs two classes, both present in the test set.")
    table(pd.DataFrame(per_class_table(run.actual, run.predicted, run.classes)))


def _importance(run: TrainingRun, pick: int) -> None:
    st.caption("Each predictor is shuffled in the test set to see how much the score suffers. Related predictors can hide each other, and importance is not a cause.")
    key = f"importance_{run.id}"
    if key not in st.session_state:
        if not st.button("Calculate importance", key=f"do_{key}"):
            return
        with st.spinner("Shuffling predictors…"):
            st.session_state[key] = training.importance(run)
    plot(plots.importance(st.session_state[key], training.scoring_name(run.config.task)[1]), f"plot_{key}")


def _what_if(run: TrainingRun, pick: int) -> None:
    st.caption("Change the values to see how the prediction reacts. It starts from a typical row.")
    values, grid = {}, st.columns(3)
    for i, name in enumerate(run.config.predictors):
        seen, key = run.x_train[name].dropna(), f"whatif_{run.id}_{name}"
        with grid[i % 3]:
            if pd.api.types.is_numeric_dtype(run.x_train[name]):
                values[name] = st.number_input(name, value=float(seen.median()) if len(seen) else 0.0, format="%.6g", key=key)
            else:
                options = list(seen.value_counts().index[:200])
                values[name] = st.selectbox(name, options, key=key)
    prediction, chances, cautions = training.predict_one(run, values)
    shown = f"{prediction:,.4g}" if isinstance(prediction, (float, np.floating)) else str(prediction)
    st.metric(f"Predicted {run.config.target}", shown)
    if run.config.task == REGRESSION:
        st.caption(f"On the test rows the typical error was {run.metrics['MAE']:,.4g} (MAE).")
    if chances:
        st.caption("Estimated probabilities: " + ", ".join(f"{c} {p:.0%}" for c, p in chances.items()))
    elif run.classes:
        st.caption("SVC gives a decision, not a probability.")
    for caution in cautions:
        st.warning(caution)


def _predictions(run: TrainingRun, pick: int) -> None:
    table(run.predictions, 200)
    st.download_button("Download held-out predictions (CSV)", run.predictions.to_csv(index=False).encode("utf-8-sig"),
                       f"predictions_{run.config.target}.csv", "text/csv", key=f"predictions_{pick}")


def _compare(runs: list, current: TrainingRun) -> None:
    same = [(i, r) for i, (_, r) in enumerate(runs) if r.split_id == current.split_id and r.config.task == current.config.task and r.positive == current.positive]
    st.caption("Only results measured on exactly the same test rows are listed, because others cannot be compared fairly.")
    rows = [{"Result": i + 1, "Algorithm": r.config.model, "Predictors": len(r.config.predictors), **r.metrics, "Training (ms)": r.fit_seconds * 1000} for i, r in same]
    rows.append({"Algorithm": "Naive rule", **current.baseline})
    table(pd.DataFrame(rows))
    if len(same) > 2:
        st.caption("Choosing the best of many results on one test set makes it look slightly better than it is. Use cross-validation to choose.")
