import math

import numpy as np
import pandas as pd
import pytest

from pybi.errors import PyBIError
from pybi.ml.evaluation import beats_baseline, classification_metrics, regression_metrics
from pybi.ml.models import CLASSIFICATION, MODELS, REGRESSION, models_for
from pybi.ml.training import TrainingConfig, importance, predict_one, suggest_task, train


# -------------------------------------------------------------- metrics by hand
def test_regression_metrics_by_hand():
    actual, predicted = np.array([3.0, 5.0, 8.0]), np.array([2.0, 5.0, 10.0])  # errors 1, 0, -2
    m = regression_metrics(actual, predicted)
    mean = 16 / 3
    total = sum((a - mean) ** 2 for a in actual)
    assert m["MAE"] == pytest.approx(1) and m["RMSE"] == pytest.approx(math.sqrt(5 / 3)) and m["R²"] == pytest.approx(1 - 5 / total)


def test_binary_metrics_by_hand():
    actual = np.array(list("YYYYNNNNNN"), dtype=object)
    predicted = np.array(list("YYNNYNNNNN"), dtype=object)  # for Y: 2 true positives, 1 false positive, 2 false negatives
    yes = classification_metrics(actual, predicted, "Y")
    assert yes["Accuracy"] == 0.7 and yes["Precision"] == pytest.approx(2 / 3) and yes["Recall"] == 0.5
    assert yes["F1-score"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5)) and yes["Balanced accuracy"] == pytest.approx((0.5 + 5 / 6) / 2)
    no = classification_metrics(actual, predicted, "N")  # changing the positive class changes the result
    assert no["Precision"] == pytest.approx(5 / 7) and no["Recall"] == pytest.approx(5 / 6)
    macro = classification_metrics(actual, predicted, None)
    assert macro["Precision"] == pytest.approx((2 / 3 + 5 / 7) / 2)


# --------------------------------------------------------------------- training
GRADES = ("study_hours", "attendance_pct", "previous_grade", "tutoring", "programme")


@pytest.mark.parametrize("model", models_for(REGRESSION))
def test_every_regression_model_beats_the_average(education, model):
    run = train(education, TrainingConfig(REGRESSION, "final_grade", GRADES, model))
    assert run.metrics["R²"] > 0.3 > run.baseline["R²"]
    assert len(run.predictions) == len(run.x_test) and not set(run.x_test.index) & set(run.x_train.index)


@pytest.mark.parametrize("model", models_for(CLASSIFICATION))
def test_every_classification_model_works(education, sensors, model):
    binary = train(education, TrainingConfig(CLASSIFICATION, "outcome", GRADES, model, positive="Fail"))
    assert binary.metrics["Balanced accuracy"] > 0.6 and binary.metrics["ROC AUC"] > 0.7 and binary.positive == "Fail"
    many = train(sensors, TrainingConfig(CLASSIFICATION, "state", ("load_pct", "temperature_c", "vibration_mm_s", "machine"), model))
    assert many.classes == ["fault", "normal", "warning"] and "ROC AUC" not in many.metrics


def test_same_seed_same_result(education):
    config = TrainingConfig(CLASSIFICATION, "outcome", GRADES, "Random Forest Classifier", {"n_estimators": 30})
    a, b = train(education, config), train(education, config)
    assert (a.predicted == b.predicted).all() and a.split_id == b.split_id


def test_preprocessing_learns_nothing_from_the_test_set(education):
    """Wreck the test rows. Everything learned in training must stay identical."""
    config = TrainingConfig(REGRESSION, "final_grade", GRADES, "Ridge Regression")
    clean = train(education, config)
    wrecked = education.copy()
    wrecked.loc[clean.x_test.index, ["study_hours", "attendance_pct", "previous_grade"]] = 1e6
    wrecked.loc[clean.x_test.index, "programme"] = "Never seen before"
    dirty = train(wrecked, config)
    assert dirty.x_test.index.equals(clean.x_test.index)
    np.testing.assert_array_equal(clean.pipeline["model"].coef_, dirty.pipeline["model"].coef_)
    fill = clean.pipeline["prepare"].named_transformers_["numbers"]["fill"].statistics_
    np.testing.assert_array_equal(fill, clean.x_train[["study_hours", "attendance_pct", "previous_grade"]].median())


def test_linear_regression_matches_the_normal_equations(sensors):
    df = sensors[sensors["temperature_c"] < 900]
    run = train(df, TrainingConfig(REGRESSION, "energy_kwh", ("load_pct", "temperature_c"), "Linear Regression"))
    a = np.column_stack([np.ones(len(run.x_train)), run.x_train])
    weights = np.linalg.lstsq(a, df.loc[run.x_train.index, "energy_kwh"], rcond=None)[0]
    expected = np.column_stack([np.ones(len(run.x_test)), run.x_test]) @ weights
    np.testing.assert_allclose(run.predicted, expected, rtol=1e-8)


def test_chronological_split_never_trains_on_the_future(sensors):
    shuffled = sensors.sample(frac=1, random_state=0)
    config = TrainingConfig(REGRESSION, "energy_kwh", ("load_pct",), "Linear Regression", split="chronological", time_column="timestamp", folds=3)
    run = train(shuffled, config)
    assert shuffled.loc[run.x_train.index, "timestamp"].max() < shuffled.loc[run.x_test.index, "timestamp"].min()
    assert shuffled.loc[run.x_train.index, "timestamp"].is_monotonic_increasing and len(run.cv_scores) == 3


def test_tuning_and_folds(education):
    run = train(education, TrainingConfig(CLASSIFICATION, "outcome", GRADES, "Support Vector Machine (SVC)", tune=True, folds=3))
    assert set(run.best_params) == {"C", "gamma"} and len(run.cv_scores) == 3


def test_importance_and_what_if(education):
    run = train(education, TrainingConfig(CLASSIFICATION, "outcome", GRADES, "Logistic Regression"))
    assert importance(run)["Predictor"].iloc[0] == "previous_grade" or importance(run)["Score drop"].iloc[0] > 0
    values = {"study_hours": 500, "attendance_pct": 90, "previous_grade": 15, "tutoring": "Yes", "programme": "Unknown"}
    prediction, chances, cautions = predict_one(run, values)
    assert prediction in ("Pass", "Fail") and sum(chances.values()) == pytest.approx(1) and "study_hours" in cautions[0]


def test_repeated_rows_across_the_split_are_reported(education):
    run = train(education, TrainingConfig(REGRESSION, "final_grade", GRADES, "Linear Regression", test_size=0.5))
    assert any("identical to a training row" in n for n in run.notes)


def test_boolean_target_and_boolean_predictor(sales):
    run = train(sales, TrainingConfig(CLASSIFICATION, "returned", ("discount_pct", "units"), "Naive Bayes", positive="True"))
    assert run.classes == ["False", "True"]
    assert train(sales, TrainingConfig(REGRESSION, "revenue", ("returned", "units"), "Linear Regression")).metrics["MAE"] > 0


@pytest.mark.parametrize("change", [
    {"predictors": ()}, {"predictors": ("outcome",)}, {"target": "nope"}, {"task": REGRESSION, "model": "Linear Regression"},
    {"model": "Linear Regression"}, {"predictors": ("nope",)}, {"target": "student_code"}, {"test_size": 0.9}, {"split": "chronological"},
    {"positive": "Maybe"}, {"params": {"C": -1.0}},
])
def test_impossible_requests_are_explained(education, change):
    base = {"task": CLASSIFICATION, "target": "outcome", "predictors": GRADES, "model": "Logistic Regression"}
    with pytest.raises(PyBIError):
        train(education, TrainingConfig(**{**base, **change}))


def test_too_little_data_and_single_class(education):
    config = TrainingConfig(CLASSIFICATION, "outcome", GRADES, "Naive Bayes")
    with pytest.raises(PyBIError, match="rows"):
        train(education.head(10), config)
    with pytest.raises(PyBIError, match="single class"):
        train(education[education["outcome"] == "Pass"], config)
    rare = education.copy()
    rare.loc[0, "outcome"] = "Absent"
    with pytest.raises(PyBIError, match="Only one example"):
        train(rare, config)


def test_task_suggestion(education):
    assert suggest_task(education["final_grade"]) == REGRESSION and suggest_task(education["outcome"]) == CLASSIFICATION
    assert {"Linear Regression", "Logistic Regression", "Support Vector Machine (SVC)", "Naive Bayes"} <= set(MODELS)


def test_high_accuracy_does_not_hide_a_useless_model(sales):
    run = train(sales, TrainingConfig(CLASSIFICATION, "returned", ("units", "unit_price"), "Logistic Regression", positive="True"))
    assert run.metrics["Accuracy"] > 0.9 and not beats_baseline(run.metrics, run.baseline)
    assert any("never predicted: True" in n for n in run.notes)
