"""Expected values are computed with the csv and math modules, not with pandas."""

import csv
import json
import math
import statistics

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, load_sample
from pybi.core import charts, filters, metrics, report
from pybi.core.charts import ChartSpec
from pybi.core.filters import Filter
from pybi.core.metrics import KPI
from pybi.core.profiling import numeric_summary, schema
from pybi.errors import PyBIError


@pytest.fixture(scope="module")
def rows():
    with open(ROOT / "sample_data" / "sales.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_every_aggregation_matches_plain_python(sales, rows):
    revenue = [float(r["revenue"]) for r in rows]
    discounts = [float(r["discount_pct"]) for r in rows if r["discount_pct"]]
    assert metrics.compute(sales, "count rows") == len(rows)
    assert metrics.compute(sales, "count values", "discount_pct") == len(discounts)
    assert metrics.compute(sales, "sum", "revenue") == pytest.approx(math.fsum(revenue), rel=1e-12)
    assert metrics.compute(sales, "mean", "discount_pct") == pytest.approx(statistics.fmean(discounts), rel=1e-12)
    assert metrics.compute(sales, "median", "revenue") == pytest.approx(statistics.median(revenue), rel=1e-12)
    assert metrics.compute(sales, "std dev", "revenue") == pytest.approx(statistics.stdev(revenue), rel=1e-12)
    assert metrics.compute(sales, "min", "revenue") == min(revenue)
    assert metrics.compute(sales, "max", "revenue") == max(revenue)
    assert metrics.compute(sales, "distinct count", "product") == len({r["product"] for r in rows})


def test_grouping_matches_and_keeps_missing_groups(sales, rows):
    expected = {}
    for r in rows:
        expected.setdefault(r["region"] or "(missing)", []).append(float(r["revenue"]))
    table = metrics.aggregate(sales, ["region"], "sum", "revenue")
    assert dict(zip(table["region"], table.iloc[:, -1])) == pytest.approx({k: math.fsum(v) for k, v in expected.items()})


def test_monthly_grouping(sales, rows):
    expected = {}
    for r in rows:
        expected[r["order_date"][:7]] = expected.get(r["order_date"][:7], 0) + 1
    table = metrics.aggregate(sales, ["order_date"], "count rows", grains={"order_date": "month"})
    assert {d.strftime("%Y-%m"): n for d, n in table.itertuples(index=False)} == expected


def test_missing_is_not_zero():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [np.nan, np.nan, 2.0]})
    assert math.isnan(metrics.compute(df[df.g == "a"], "sum", "v"))
    assert math.isnan(metrics.aggregate(df, ["g"], "sum", "v").iloc[0, 1])
    assert metrics.format_value(float("nan")) == "n/a"


def test_meaningless_calculations_are_refused(sales):
    for aggregation, column in (("sum", "product"), ("mean", "order_date"), ("sum", None), ("zzz", "units"), ("sum", "nope")):
        with pytest.raises(PyBIError):
            metrics.compute(sales, aggregation, column)


def test_filters_match_plain_python(sales, rows):
    chosen = [Filter("product", "category", ("Laptop", "Phone")), Filter("units", "range", low=2, high=5),
              Filter("order_date", "date", low="2025-03-01", high="2025-06-30")]
    expected = [r for r in rows if r["product"] in ("Laptop", "Phone") and 2 <= int(r["units"]) <= 5
                and "2025-03-01" <= r["order_date"] <= "2025-06-30"]
    assert len(filters.apply(sales, chosen)) == len(expected) > 0


def test_filter_limits_and_missing():
    df = pd.DataFrame({"t": pd.to_datetime(["2024-01-01 00:00", "2024-01-02 23:59", "2024-01-03 00:00", None]), "n": [1, 2, 3, np.nan]})
    day = Filter("t", "date", low="2024-01-01", high="2024-01-02")
    assert filters.mask(df, day).tolist() == [True, True, False, False]
    assert filters.mask(df, Filter("n", "range", low=2, high=3, include_missing=True)).tolist() == [False, True, True, True]


# ---------------------------------------------------------------------- charts
def test_suggestions_draw_on_every_domain(any_sample):
    suggested = charts.suggest(any_sample.df)
    assert len(suggested) >= 5
    for spec in suggested:
        assert len(charts.build(spec, any_sample.df).figure.data) > 0


@pytest.mark.parametrize("kind", list(charts.KINDS))
def test_every_chart_type(sales, kind):
    spec = {
        "scatter": ChartSpec(kind, x="unit_price", y="revenue", color="product", trend=True), "histogram": ChartSpec(kind, x="revenue"),
        "box": ChartSpec(kind, y="revenue", color="region"), "violin": ChartSpec(kind, y="revenue"),
        "heatmap": ChartSpec(kind, columns=("units", "revenue")), "line": ChartSpec(kind, x="order_date", y="revenue", aggregation="sum", grain="month"),
        "area": ChartSpec(kind, x="order_date", y="revenue", aggregation="sum", grain="month", color="product"),
    }.get(kind, ChartSpec(kind, x="product", y="revenue", aggregation="sum"))
    result = charts.build(spec, sales)
    json.loads(result.figure.to_json())
    if kind in charts.AGGREGATED:
        assert result.data.iloc[:, -1].sum() == pytest.approx(sales["revenue"].sum())


def test_pie_merges_without_losing_anything():
    df = pd.DataFrame({"g": [f"g{i}" for i in range(12) for _ in range(i + 1)]})
    result = charts.build(ChartSpec("pie", x="g"), df)
    assert len(result.figure.data[0].labels) == charts.MAX_SLICES
    assert sum(result.figure.data[0]["values"]) == len(df) and len(result.data) == 12 and result.notes


def test_bar_limit_is_announced():
    df = pd.DataFrame({"g": [f"g{i}" for i in range(30)], "v": range(30)})
    result = charts.build(ChartSpec("bar", x="g", y="v", aggregation="sum", top_n=5), df)
    assert set(result.data["g"]) == {"g29", "g28", "g27", "g26", "g25"} and "5 highest of 30" in result.notes[0]


def test_colours_do_not_change_when_filtering(sales):
    spec = ChartSpec("bar", x="region", color="product")
    def colors(df):
        return {t.name: t.marker.color for t in charts.build(spec, df, sales).figure.data}
    everything, part = colors(sales), colors(sales[sales["product"].isin(["Monitor", "Phone"])])
    assert len(part) == 2 and all(everything[k] == v for k, v in part.items())


def test_gaps_in_time_are_not_drawn_as_zero():
    df = pd.DataFrame({"d": pd.to_datetime(["2024-01-05", "2024-03-05"]), "v": [1.0, 3.0]})
    result = charts.build(ChartSpec("line", x="d", y="v", aggregation="sum", grain="month"), df)
    y = np.asarray(result.figure.data[0].y, dtype=float)
    assert y[0] == 1 and np.isnan(y[1]) and y[2] == 3 and "gaps" in result.notes[0]


def test_box_quartiles_equal_the_profile(sales):
    summary = numeric_summary(sales).set_index("Column").loc["revenue"]
    box = charts.build(ChartSpec("box", y="revenue"), sales).figure.data[0]
    assert (box.q1[0], box.median[0], box.q3[0]) == (summary["25%"], summary["Median"], summary["75%"])


def test_histogram_counts(sales):
    whole = charts.build(ChartSpec("histogram", x="units"), sales)
    assert whole.data["Number of rows"].tolist() == [int((sales["units"] == v).sum()) for v in range(sales["units"].min(), sales["units"].max() + 1)]
    assert charts.build(ChartSpec("histogram", x="revenue", bins=30), sales).data["Number of rows"].sum() == len(sales)


def test_trend_by_hand():
    slope, intercept, r = charts.trend(pd.Series([1, 2, 3]), pd.Series([2, 4, 7]))
    assert (slope, intercept) == pytest.approx((2.5, -2 / 3)) and r == pytest.approx(5 / math.sqrt(2 * 38 / 3))
    assert charts.trend(pd.Series([1, 1]), pd.Series([1, 2])) is None


@pytest.mark.parametrize("spec", [
    ChartSpec("bar"), ChartSpec("bar", x="nope"), ChartSpec("pie", x="product", y="revenue", aggregation="mean"),
    ChartSpec("scatter", x="product", y="revenue"), ChartSpec("scatter", x="units", y="units"), ChartSpec("heatmap", columns=("units",)),
    ChartSpec("line", x="product"), ChartSpec("bar", x="product", color="product"), ChartSpec("zzz"),
])
def test_invalid_charts_are_refused(sales, spec):
    with pytest.raises(PyBIError):
        charts.build(spec, sales)


def test_chart_on_no_records(sales):
    with pytest.raises(PyBIError, match="No records"):
        charts.build(ChartSpec("bar", x="product"), sales.iloc[:0])


# --------------------------------------------------------------------- reports
@pytest.fixture
def sample_report():
    return report.Report(
        "Sales <b>", "desc", 2, [ChartSpec("bar", x="product", y="revenue", aggregation="sum"), ChartSpec("heatmap", columns=("units", "revenue"))],
        [KPI("Total", "sum", "revenue", 2, "USD")], [Filter("product", "category", ("Phone",)), Filter("units", "range", low=1, high=9)])


def test_report_round_trip(sales, sample_report):
    loaded, skipped = report.from_json(report.to_json(sample_report, "sales.csv", schema(sales)))
    assert loaded == sample_report and not skipped and report.validate(loaded, schema(sales)) == []


def test_report_file_contains_no_data(sales, sample_report):
    text = report.to_json(sample_report, "sales.csv", schema(sales))
    assert str(sales["revenue"].iloc[0]) not in text


def test_report_on_another_dataset_lists_problems(sample_report):
    kept, removed = report.keep_compatible(sample_report, load_sample("sensors").df)
    assert kept.charts == kept.kpis == kept.filters == [] and len(removed) >= 5


@pytest.mark.parametrize("text", ["", "{", "[]", "{}", '{"pybi_report": 99}'])
def test_bad_report_files(text):
    with pytest.raises(PyBIError):
        report.from_json(text)


def test_damaged_entries_are_skipped_one_by_one():
    text = json.dumps({"pybi_report": 1, "charts": [{"kind": "bar", "x": "a"}, {"kind": "zzz"}, 5, {"kind": "bar", "bins": "x"}], "kpis": [{}], "filters": 3})
    loaded, skipped = report.from_json(text)
    assert len(loaded.charts) == 1 and len(skipped) == 5


def test_html_report_is_escaped_and_offline(sales, sample_report):
    page = report.to_html(sample_report, filters.apply(sales, sample_report.filters), sales, "sales.csv", "x")
    assert "Sales &lt;b&gt;" in page and "<script src=" not in page
    assert metrics.format_value(sales.loc[sales["product"].eq("Phone") & sales["units"].between(1, 9), "revenue"].sum(), 2, "USD") in page
