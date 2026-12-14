import numpy as np
import pandas as pd
import pytest

from pybi.core import cleaning
from pybi.core.cleaning import Step, apply_step, recipe_from_json, recipe_to_json, replay
from pybi.core.profiling import health, quality_warnings
from pybi.errors import PyBIError


@pytest.fixture
def df():
    return pd.DataFrame({
        "n": [1.0, 2.0, np.nan, 9.0, 9.0], "t": pd.Series([" a ", "A", "b", None, None], dtype=object),
        "price": pd.Series(["$1,200", "15%", "oops", "7", "7"], dtype=object),
        "d": pd.to_datetime(["2024-01-01", None, "2024-01-03", "2024-01-04", "2024-01-04"]),
    })


def run(df, op, **params):
    return apply_step(df, Step(op, params))[0]


def test_imputation_values(df):
    assert run(df, "impute", columns=["n"], strategy="mean")["n"].iloc[2] == (1 + 2 + 9 + 9) / 4
    assert run(df, "impute", columns=["n"], strategy="median")["n"].iloc[2] == (2 + 9) / 2
    assert run(df, "impute", columns=["n"], strategy="mode")["n"].iloc[2] == 9
    assert run(df, "impute", columns=["n"], strategy="constant", value="4.5")["n"].iloc[2] == 4.5
    assert run(df, "impute", columns=["n"], strategy="forward fill")["n"].iloc[2] == 2
    assert run(df, "impute", columns=["d"], strategy="constant", value="2020-05-06")["d"].iloc[1] == pd.Timestamp("2020-05-06")


def test_rows_and_duplicates(df):
    assert len(run(df, "drop_missing", columns=["n"])) == 4
    assert len(run(df, "drop_missing", columns=["n", "t"], how="all")) == 5
    assert len(run(df, "drop_duplicates")) == 4


def test_conversion_reports_invalid_values(df):
    with pytest.raises(PyBIError, match="oops"):
        run(df, "convert_type", column="price", target="numeric")
    out = run(df, "convert_type", column="price", target="numeric", allow_invalid=True)["price"]
    assert out.iloc[0] == 1200 and out.iloc[1] == 15 and pd.isna(out.iloc[2])
    _, invalid = cleaning.try_convert(df["price"], "numeric")
    assert invalid.to_dict() == {"oops": 1}


def test_text_outliers_range_and_calculation(df):
    assert run(df, "tidy_text", columns=["t"], case="lower")["t"].iloc[:3].tolist() == ["a", "a", "b"]
    data = pd.DataFrame({"v": [1.0, 2, 3, 4, 5, 100], "z": [0.0, 1, 2, 4, 5, 10]})
    # quartiles 2.25 and 4.75, so the upper limit is 4.75 + 1.5 * 2.5 = 8.5
    assert run(data, "outliers", columns=["v"], method="clip")["v"].max() == 8.5
    assert len(run(data, "outliers", columns=["v"], method="remove")) == 5
    assert run(data, "keep_range", column="v", low=2, high=4)["v"].tolist() == [2, 3, 4]
    ratio = run(data, "calculate", new_name="r", left="v", operator="/", right_column="z")["r"]
    assert pd.isna(ratio.iloc[0]) and ratio.iloc[1] == 2
    assert run(df, "date_part", column="d", part="weekday")["d_weekday"].iloc[0] == "Monday"


def test_original_is_never_modified(df):
    before = df.copy(deep=True)
    recipe = [Step("impute", {"columns": ["n"], "strategy": "mean"}), Step("tidy_text", {"columns": ["t"], "case": "upper"}),
              Step("drop_duplicates"), Step("rename_column", {"column": "n", "new_name": "m"})]
    cleaned, history = replay(df, recipe)
    pd.testing.assert_frame_equal(df, before)
    assert list(cleaned.columns)[0] == "m" and len(history) == 4
    again, _ = replay(df, recipe_from_json(recipe_to_json(recipe)))
    pd.testing.assert_frame_equal(cleaned, again)


@pytest.mark.parametrize("op, params", [
    ("nope", {}), ("impute", {"columns": ["t"], "strategy": "mean"}), ("impute", {"columns": [], "strategy": "mean"}),
    ("impute", {"columns": ["n"], "strategy": "constant", "value": "abc"}), ("drop_columns", {"columns": ["zzz"]}),
    ("drop_columns", {"columns": ["n", "t", "price", "d"]}), ("rename_column", {"column": "n", "new_name": "t"}),
    ("impute", {"wrong": 1}), ("keep_range", {"column": "n", "low": 500, "high": 600, "keep_missing": False}),
    ("replace_value", {"column": "t", "old": "zzz", "new": "y"}), ("date_part", {"column": "n", "part": "year"}),
])
def test_invalid_steps_are_refused(df, op, params):
    with pytest.raises(PyBIError):
        apply_step(df, Step(op, params))


def test_leaky_steps_are_recognised():
    assert cleaning.leaks_into_test(Step("impute", {"strategy": "mean"}))
    assert cleaning.leaks_into_test(Step("outliers"))
    assert not cleaning.leaks_into_test(Step("impute", {"strategy": "constant"}))


def test_health_score_by_hand():
    df = pd.DataFrame({"a": [1.0, 1.0, None, 4.0], "b": ["x", "x", "y", "z"]})
    h = health(df)  # 7 of 8 cells filled, 1 of 4 rows repeated, no broken column
    assert (h.completeness, h.uniqueness, h.consistency) == (87.5, 75.0, 100.0)
    assert h.score == 0.5 * 87.5 + 0.25 * 75 + 0.25 * 100


def test_warnings_find_the_planted_defects(sales, education):
    found = {(w.column, w.message) for w in quality_warnings(sales)}
    assert ("(all)", "12 exact duplicate row(s)") in found
    assert ("region", "Some values have extra spaces") in found
    assert not any("numbers stored as text" in w.message for w in quality_warnings(education))


def test_identifiers_are_found_even_with_repeated_rows(sales, education):
    assert ("order_id", "Looks like a row identifier") in {(w.column, w.message) for w in quality_warnings(sales)}
    assert ("student_code", "Every value is different") in {(w.column, w.message) for w in quality_warnings(education)}
    from pybi.core.charts import suggest
    assert not any("order_id" in (s.x, s.y, s.color, *s.columns) for s in suggest(sales))
