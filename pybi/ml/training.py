"""Train and evaluate one model without leaking test data into training.

Order of work: check the request, split the rows, then fit a single Pipeline
(fill gaps, encode, scale, model) on the training rows only.
"""

from __future__ import annotations

import hashlib
import time
import uuid
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import (
    GridSearchCV, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pybi.core import parsing
from pybi.core.metrics import MISSING_LABEL
from pybi.core.profiling import DATETIME, NUMERIC, schema, semantic_type
from pybi.errors import PyBIError
from pybi.ml.evaluation import classification_metrics, regression_metrics, undefined_notes
from pybi.ml.models import CLASSIFICATION, MODELS, REGRESSION, defaults

MIN_ROWS = 20
MAX_CLASSES = 30
MAX_CATEGORIES = 30  # per predictor; rarer values share one column
SVC_SLOW_ROWS = 10_000


@dataclass(frozen=True)
class TrainingConfig:
    task: str
    target: str
    predictors: tuple[str, ...]
    model: str
    params: dict = field(default_factory=dict)
    test_size: float = 0.2
    split: str = "random"  # random or chronological
    time_column: str | None = None
    seed: int = 42
    folds: int = 0  # 0 = no cross-validation
    tune: bool = False
    positive: str | None = None  # binary classification only


@dataclass
class TrainingRun:
    config: TrainingConfig
    pipeline: Pipeline
    metrics: dict[str, float]
    baseline: dict[str, float]
    predictions: pd.DataFrame  # held-out rows only
    actual: np.ndarray
    predicted: np.ndarray
    classes: list[str]
    positive: str | None
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    notes: list[str]
    fit_seconds: float
    predict_seconds: float
    split_id: str
    cv_scores: np.ndarray | None = None
    best_params: dict | None = None
    roc: tuple[np.ndarray, np.ndarray] | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


# ---------------------------------------------------------------------- checks
def check(config: TrainingConfig, columns: dict[str, str]) -> None:
    """Refuse impossible requests before doing any work."""
    if config.model not in MODELS or MODELS[config.model].task != config.task:
        raise PyBIError(f"'{config.model}' cannot be used for {config.task.lower()}.")
    if config.target not in columns:
        raise PyBIError("Choose a target column that exists in the dataset.")
    if not config.predictors:
        raise PyBIError("Choose at least one predictor.")
    if config.target in config.predictors:
        raise PyBIError("The target cannot also be a predictor: the model would simply copy the answer.")
    unknown = [c for c in config.predictors if c not in columns]
    if unknown:
        raise PyBIError(f"Predictor(s) not found: {', '.join(unknown)}.")
    dates = [c for c in config.predictors if columns[c] == DATETIME]
    if dates:
        raise PyBIError(f"Dates cannot be predictors directly: {', '.join(dates)}. Extract the month or weekday in Data Cleaning.")
    if config.task == REGRESSION and columns[config.target] != NUMERIC:
        raise PyBIError(f"Regression predicts a number, but '{config.target}' is {columns[config.target]}. Use classification.")
    if config.task == CLASSIFICATION and columns[config.target] == DATETIME:
        raise PyBIError("A date cannot be a class.")
    if not 0.05 <= config.test_size <= 0.5:
        raise PyBIError("The test share must be between 5% and 50%.")
    if config.split == "chronological" and columns.get(config.time_column or "") not in (DATETIME, NUMERIC):
        raise PyBIError("A chronological split needs a date column or a numeric time column.")


def suggest_task(series: pd.Series) -> str:
    return REGRESSION if semantic_type(series) == NUMERIC and series.nunique() > 10 else CLASSIFICATION


def _prepare(df: pd.DataFrame, config: TrainingConfig, notes: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Select rows and columns. Nothing is learned from the data here."""
    rows = df[df[config.target].notna()]
    if len(rows) < len(df):
        notes.append(f"{len(df) - len(rows):,} row(s) without a target value were left out.")
    if config.split == "chronological":
        dated = rows[rows[config.time_column].notna()]
        if len(dated) < len(rows):
            notes.append(f"{len(rows) - len(dated):,} row(s) without a time value were left out.")
        rows = dated
    if len(rows) < MIN_ROWS:
        raise PyBIError(f"Only {len(rows)} usable rows. At least {MIN_ROWS} are needed to train and test a model.")

    kinds = schema(df)
    x = pd.DataFrame(
        {c: rows[c].astype("float64") if kinds[c] == NUMERIC else parsing.as_text(rows[c]) for c in config.predictors},
        index=rows.index,
    )
    empty = [c for c in x if x[c].isna().all()]
    if empty:
        raise PyBIError(f"These predictors are empty: {', '.join(empty)}.")
    if config.task == REGRESSION:
        y = rows[config.target].astype("float64")
        if y.nunique() < 2:
            raise PyBIError("The target always has the same value, so there is nothing to predict.")
        return x, y
    y = parsing.as_text(rows[config.target])
    classes = y.value_counts()
    if len(classes) < 2:
        raise PyBIError("The target has a single class. Classification needs at least two.")
    if len(classes) > MAX_CLASSES:
        raise PyBIError(f"The target has {len(classes)} different values. This looks like a number or a label, not a class.")
    if config.positive is not None and len(classes) == 2 and config.positive not in classes.index:
        raise PyBIError(f"The positive class '{config.positive}' does not exist in the target.")
    return x, y


def _split(y: pd.Series, df: pd.DataFrame, config: TrainingConfig, notes: list[str]) -> tuple[pd.Index, pd.Index]:
    """Return the row labels of the training set and of the test set."""
    if config.split == "chronological":
        times = df.loc[y.index, config.time_column].sort_values(kind="stable")
        boundary = times.iloc[round(len(times) * (1 - config.test_size))]
        train, test = times.index[times < boundary], times.index[times >= boundary]  # equal times stay together
        if len(train) < MIN_ROWS // 2 or len(test) < 2:
            raise PyBIError("The time column does not have enough different values for a chronological split.")
        notes.append(f"Training uses everything before {parsing.label_text(boundary)}; the test uses that moment and later.")
    else:
        stratify = None
        if config.task == CLASSIFICATION:
            counts = y.value_counts()
            rare = counts[counts < 2].index.tolist()
            if rare:
                raise PyBIError(f"Only one example of class: {', '.join(rare)}. Merge or remove it in Data Cleaning.")
            if int(config.test_size * len(y)) < len(counts):
                raise PyBIError("The test set is too small to hold every class. Raise the test share.")
            stratify = y
        train, test = train_test_split(y.index, test_size=config.test_size, random_state=config.seed, stratify=stratify)
    if config.task == CLASSIFICATION and y.loc[train].nunique() < 2:
        raise PyBIError("The training period contains a single class. Use a random split or a smaller test share.")
    return train, test


# -------------------------------------------------------------------- pipeline
def build_pipeline(x: pd.DataFrame, config: TrainingConfig) -> Pipeline:
    """Everything that learns from data lives in here, so it only ever sees training rows."""
    info = MODELS[config.model]
    numbers = [c for c in x if pd.api.types.is_numeric_dtype(x[c])]
    texts = [c for c in x if c not in numbers]
    numeric_steps: list = [("fill", SimpleImputer(strategy="median", keep_empty_features=True))]
    if info.scale:
        numeric_steps.append(("scale", StandardScaler()))
    text_steps = [
        ("fill", SimpleImputer(strategy="constant", fill_value=MISSING_LABEL)),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=MAX_CATEGORIES, sparse_output=False)),
    ]
    prepare = ColumnTransformer([("numbers", Pipeline(numeric_steps), numbers), ("text", Pipeline(text_steps), texts)])
    return Pipeline([("prepare", prepare), ("model", info.build(defaults(config.model) | config.params, config.seed))])


def _folds(config: TrainingConfig, y: pd.Series):
    n = config.folds or 3
    if config.split == "chronological":
        return TimeSeriesSplit(n)  # always validates on later rows
    if config.task == CLASSIFICATION:
        if y.value_counts().min() < n:
            raise PyBIError(f"The rarest class has fewer than {n} training rows. Use fewer folds.")
        return StratifiedKFold(n, shuffle=True, random_state=config.seed)
    return KFold(n, shuffle=True, random_state=config.seed)


def scoring_name(task: str) -> tuple[str, str]:
    """(scikit-learn name, readable name) of the score used for folds and importance."""
    return ("r2", "R²") if task == REGRESSION else ("f1_macro", "macro F1")


def _fit(x: pd.DataFrame, y: pd.Series, config: TrainingConfig, notes: list[str]):
    """Fit on training rows: optional search, optional cross-validation, final fit."""
    pipeline, scores, best = build_pipeline(x, config), None, None
    scoring = scoring_name(config.task)[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if config.tune and MODELS[config.model].grid:
                grid = {f"model__{k}": v for k, v in MODELS[config.model].grid.items()}
                search = GridSearchCV(pipeline, grid, cv=_folds(config, y), scoring=scoring, error_score="raise", refit=False)
                search.fit(x, y)
                best = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
                pipeline.set_params(**search.best_params_)
                notes.append("The search chose its settings with cross-validation on the training set. The test set was not used.")
            if config.folds:
                scores = cross_val_score(pipeline, x, y, cv=_folds(config, y), scoring=scoring, error_score="raise")
            started = time.perf_counter()
            pipeline.fit(x, y)
            seconds = time.perf_counter() - started
        except PyBIError:
            raise
        except ValueError as exc:
            raise PyBIError(f"The model could not be trained with these settings: {exc}") from exc
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        notes.append("The model stopped before it fully settled. Lower C or use fewer predictors.")
    return pipeline, scores, best, seconds


def train(df: pd.DataFrame, config: TrainingConfig) -> TrainingRun:
    """Train, then evaluate once on rows the model has never seen."""
    check(config, schema(df))
    notes: list[str] = []
    x, y = _prepare(df, config, notes)
    train_rows, test_rows = _split(y, df, config, notes)
    x_train, x_test, y_train, y_test = x.loc[train_rows], x.loc[test_rows], y.loc[train_rows], y.loc[test_rows]
    notes += _data_notes(x_train, x_test, y_train, y_test, config)
    pipeline, cv_scores, best, fit_seconds = _fit(x_train, y_train, config, notes)

    started = time.perf_counter()
    predicted = np.asarray(pipeline.predict(x_test))
    predict_seconds = time.perf_counter() - started
    actual = y_test.to_numpy()
    classes = sorted(y.unique()) if config.task == CLASSIFICATION else []
    positive = (config.positive or classes[-1]) if len(classes) == 2 else None

    # The baseline is a naive rule judged on the same test rows.
    if config.task == REGRESSION:
        naive = DummyRegressor(strategy="mean").fit(x_train, y_train).predict(x_test)
        results, base = regression_metrics(actual, predicted), regression_metrics(actual, naive)
        if results["R²"] > 0.999:
            notes.append("Almost perfect score. Check that no predictor is calculated from the target.")
    else:
        naive = np.asarray(DummyClassifier(strategy="most_frequent").fit(x_train, y_train).predict(x_test))
        results, base = classification_metrics(actual, predicted, positive), classification_metrics(actual, naive, positive)
        notes += undefined_notes(actual, predicted, classes)
        if results["Accuracy"] == 1:
            notes.append("Every test prediction is right. Check that no predictor already contains the answer.")

    roc = None
    if positive and len(set(actual)) == 2:
        scores = positive_scores(pipeline, x_test, positive)
        results["ROC AUC"], base["ROC AUC"] = float(roc_auc_score(actual == positive, scores)), 0.5
        roc = roc_curve(actual == positive, scores)[:2]

    return TrainingRun(
        config=config, pipeline=pipeline, metrics=results, baseline=base, actual=actual, predicted=predicted,
        predictions=_prediction_table(df, x_test.index, actual, predicted, config), classes=classes, positive=positive,
        x_train=x_train, x_test=x_test, notes=notes, fit_seconds=fit_seconds, predict_seconds=predict_seconds,
        split_id=_split_id(config.target, y_test), cv_scores=cv_scores, best_params=best, roc=roc,
    )


def _data_notes(x_train, x_test, y_train, y_test, config: TrainingConfig) -> list[str]:
    """Warn about situations that make the metrics less trustworthy."""
    notes = []
    if len(x_test) < 30:
        notes.append(f"The test set has only {len(x_test)} rows, so the metrics are rough estimates.")
    for c in x_train:
        if not pd.api.types.is_numeric_dtype(x_train[c]):
            distinct = x_train[c].nunique()
            if distinct > max(MAX_CATEGORIES, 0.5 * len(x_train)):
                notes.append(f"'{c}' is different on almost every row. It is probably a label and should not be a predictor.")
            elif distinct > MAX_CATEGORIES:
                notes.append(f"'{c}' has {distinct} categories. The rarest ones share one group.")
        elif config.task == REGRESSION and x_train[c].nunique() > 1 and abs(x_train[c].corr(y_train)) > 0.999:
            notes.append(f"'{c}' is almost a copy of the target. Is it really known before the target?")
    seen = pd.util.hash_pandas_object(x_train.assign(_y=y_train), index=False)
    tested = pd.util.hash_pandas_object(x_test.assign(_y=y_test), index=False)
    copies = int(tested.isin(seen).sum())
    if copies:
        notes.append(f"{copies} test row(s) are identical to a training row, which can flatter the results.")
    if config.model.startswith("Support Vector") and len(x_train) > SVC_SLOW_ROWS:
        notes.append("SVC cost grows at least with the square of the number of rows. A forest is faster at this size.")
    return notes


def positive_scores(pipeline: Pipeline, x: pd.DataFrame, positive: str) -> np.ndarray:
    """A number that is higher when the positive class is more likely."""
    position = list(pipeline.classes_).index(positive)
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(x)[:, position]
    margin = pipeline.decision_function(x)  # above zero points to the second class
    return margin if position == 1 else -margin


def _prediction_table(df, rows: pd.Index, actual, predicted, config: TrainingConfig) -> pd.DataFrame:
    table = df.loc[rows, list(config.predictors)].copy()
    if config.time_column and config.time_column not in table and config.time_column != config.target:
        table.insert(0, config.time_column, df.loc[rows, config.time_column])
    table.insert(0, "Row number", rows + 1, allow_duplicates=True)
    table[f"Actual {config.target}"] = actual
    table[f"Predicted {config.target}"] = predicted
    if config.task == REGRESSION:
        table["Error (actual - predicted)"] = actual - predicted
    else:
        table["Correct"] = actual == predicted
    return table


def _split_id(target: str, y_test: pd.Series) -> str:
    """Two runs can be compared only when this identifier is the same."""
    content = target + "|".join(map(str, sorted(y_test.items())))
    return hashlib.sha256(content.encode()).hexdigest()[:8]


# ---------------------------------------------------------------- after training
def importance(run: TrainingRun, max_rows: int = 500) -> pd.DataFrame:
    """How much the score drops when one predictor is shuffled in the test set."""
    x = run.x_test.sample(min(max_rows, len(run.x_test)), random_state=run.config.seed)
    y = pd.Series(run.actual, index=run.x_test.index).loc[x.index]
    result = permutation_importance(
        run.pipeline, x, y, scoring=scoring_name(run.config.task)[0], n_repeats=10, random_state=run.config.seed
    )
    table = pd.DataFrame({"Predictor": x.columns, "Score drop": result.importances_mean, "Spread": result.importances_std})
    return table.sort_values("Score drop", ascending=False).reset_index(drop=True)


def predict_one(run: TrainingRun, values: dict) -> tuple[object, dict[str, float] | None, list[str]]:
    """Predict a single imagined row: (prediction, class probabilities, cautions)."""
    row, cautions = {}, []
    for c in run.config.predictors:
        seen, value = run.x_train[c], values.get(c)
        if pd.api.types.is_numeric_dtype(seen):
            row[c] = np.nan if value is None else float(value)
            if value is not None and not seen.min() <= float(value) <= seen.max():
                cautions.append(f"'{c}' is outside the training range ({seen.min():g} to {seen.max():g}), so this is an extrapolation.")
        else:
            row[c] = np.nan if value is None else str(value)
    x = pd.DataFrame([row]).astype({c: run.x_train[c].dtype for c in row})
    prediction = run.pipeline.predict(x)[0]
    chances = None
    if run.classes and hasattr(run.pipeline, "predict_proba"):
        chances = dict(zip(run.pipeline.classes_, map(float, run.pipeline.predict_proba(x)[0])))
    return prediction, chances, cautions
