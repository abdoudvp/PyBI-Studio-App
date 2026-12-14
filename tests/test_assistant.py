import pandas as pd
import pytest

from pybi.core.assistant import Query, answer, translate
from pybi.core.filters import Filter


@pytest.mark.parametrize("question, expected", [
    ("How many rows are there?", Query("aggregate")),
    ("total number of rows", Query("aggregate")),
    ("what is the average revenue by region?", Query("aggregate", "mean", "revenue", "region")),
    ("total revenue per product", Query("aggregate", "sum", "revenue", "product")),
    ("moyenne de revenue par region", Query("aggregate", "mean", "revenue", "region")),
    ("top 3 product by total revenue", Query("aggregate", "sum", "revenue", "product", 3)),
    ("bottom 2 products by average unit price", Query("aggregate", "mean", "unit_price", "product", 2, True)),
    ("how many distinct products", Query("aggregate", "distinct count", "product")),
    ("count rows by product", Query("aggregate", "count rows", None, "product")),
    ("sum of units where product is Phone", Query("aggregate", "sum", "units", condition=Filter("product", "category", ("Phone",)))),
    ("missing values", Query("missing")), ("describe revenue", Query("describe", columns=("revenue",))),
])
def test_translation(sales, question, expected):
    assert translate(question, sales) == expected


def test_answers_use_the_real_numbers(sales):
    shown = answer("total revenue where product is phone", sales)
    assert f"{sales.loc[sales['product'] == 'Phone', 'revenue'].sum():,.2f}" in shown.text
    table = answer("top 2 product by total revenue", sales).table
    best = sales.groupby("product")["revenue"].sum().sort_values(ascending=False).head(2)
    assert table["product"].tolist() == best.index.tolist()


@pytest.mark.parametrize("question", [
    "average revenue in 2023", "average revenue for Phone", "total product", "average", "revenue", "", "who won the world cup",
    "average revenue where revenue is 5", "average revenue where product is Sofa", "sum and mean of revenue", "average revenue and units",
    "top 3 revenue by units",
])
def test_it_declines_instead_of_guessing(sales, question):
    assert not answer(question, sales).understood


@pytest.mark.parametrize("question", ["help", "columns", "insights", "correlations", "duplicates", "describe", "missing"])
def test_general_questions_work_everywhere(any_sample, question):
    assert answer(question, any_sample.df).understood


def test_empty_selection_is_handled(sales):
    assert not answer("how many rows", sales.iloc[:0]).understood


def test_correlation_matches(sensors):
    good = sensors[["load_pct", "energy_kwh"]]
    assert f"{good['load_pct'].corr(good['energy_kwh']):.3f}" in answer("correlation between load_pct and energy_kwh", sensors).text
    assert isinstance(sensors, pd.DataFrame)
