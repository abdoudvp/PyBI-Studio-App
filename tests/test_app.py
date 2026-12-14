"""End-to-end checks: every page runs on every dataset without an exception."""

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, SAMPLES, load_sample
from pybi.core import charts
from pybi.core.cleaning import Step
from pybi.core.filters import Filter
from pybi.core.metrics import KPI
from pybi.core.report import Report

PAGES = ["data_import", "explorer", "cleaning", "visualization", "dashboard", "report_builder", "ml_studio", "ask_data"]


def open_page(page: str, dataset=None, **state) -> AppTest:
    at = AppTest.from_string(f"from pybi.ui.pages import {page}\n{page}.render()", default_timeout=60)
    if dataset is not None:
        at.session_state["dataset"] = dataset
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def full_report(df) -> Report:
    return Report("Test", "", 2, charts.suggest(df), [KPI("Rows", "count rows")])


def test_app_starts_and_loads_a_sample():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    button(at, "Sales (CSV)").click().run()
    assert not at.exception and at.session_state["dataset"].name == "sales.csv"


@pytest.mark.parametrize("page", PAGES)
def test_pages_without_data(page):
    assert not open_page(page).exception


@pytest.mark.parametrize("page", PAGES)
def test_pages_on_every_domain(page, any_sample):
    at = open_page(page, any_sample, report=full_report(any_sample.df))
    assert not at.exception and not at.error


def test_cleaning_step_is_previewed_then_applied(sales):
    at = open_page("cleaning", load_sample("sales"))
    key = next(b.key for b in at.button if b.label == "Apply this step" and "_duplicates" in b.key)
    assert at.session_state["recipe"] == []  # the preview alone changes nothing
    at.button(key=key).click().run()
    assert not at.exception and at.session_state["recipe"][0].op == "drop_duplicates"
    assert len(at.session_state["cleaned"][1]) == len(sales) - 12 and len(at.session_state["dataset"].df) == len(sales)


def test_kpi_chart_and_export_share_the_filter(sales):
    filters = [Filter("product", "category", ("Phone",)), Filter("units", "range", low=2, high=5)]
    report = Report("T", "", 2, [charts.ChartSpec("bar", x="region", y="revenue", aggregation="sum")], [KPI("Total", "sum", "revenue")], filters)
    at = open_page("dashboard", load_sample("sales"), report=report)
    chosen = sales[(sales["product"] == "Phone") & sales["units"].between(2, 5)]
    assert not at.exception and at.session_state["report"].filters == filters
    assert next(m.value for m in at.metric if m.label == "Total") == f"{chosen['revenue'].sum():,.2f}"
    assert any(f"{len(chosen):,} rows" in m.value for m in at.markdown)


def test_reset_filters(sales):
    report = Report(filters=[Filter("product", "category", ("Phone",))], kpis=[KPI("Rows", "count rows")])
    at = open_page("dashboard", load_sample("sales"), report=report)
    button(at, "Reset filters").click().run()
    assert at.session_state["report"].filters == [] and next(m.value for m in at.metric if m.label == "Rows") == f"{len(sales):,}"


def test_switching_dataset_reports_what_was_removed():
    sales = load_sample("sales")
    at = open_page("data_import", sales, report=full_report(sales.df), recipe=[Step("drop_duplicates")])
    button(at, "Industrial sensors (CSV)").click().run()
    assert not at.exception and at.session_state["recipe"] == []
    assert at.session_state["report"].charts == [] and len(at.session_state["report"].kpis) == 1  # counting rows always works
    assert any("Removed" in w.value for w in at.warning)


@pytest.mark.parametrize("name, target", [("education", "final_grade"), ("education", "outcome"), ("sensors", "state"), ("sales", "revenue")])
def test_training_from_the_page(name, target):
    at = open_page("ml_studio", load_sample(name))
    next(s for s in at.selectbox if s.label == "Target").select(target).run()
    button(at, "Train the model").click().run()
    assert not at.exception and not at.error and len(at.session_state["runs"]) == 1
    button(at, "Calculate importance").click().run()
    assert not at.exception


def test_leaky_cleaning_steps_are_skipped_for_training(education):
    recipe = [Step("impute", {"columns": ["study_hours"], "strategy": "mean"}), Step("drop_duplicates")]
    at = open_page("ml_studio", load_sample("education"), recipe=recipe)
    assert any("are skipped here" in i.value for i in at.info)
    button(at, "Train the model").click().run()
    run = at.session_state["runs"][0][1]
    assert run.x_train["study_hours"].isna().any() and len(run.x_train) + len(run.x_test) == len(education) - 6


def test_chat(sales):
    at = open_page("ask_data", load_sample("sales"))
    at.chat_input[0].set_value("total revenue").run()
    assert not at.exception and any(f"{sales['revenue'].sum():,.2f}" in m.value for m in at.markdown)


def test_sample_files_exist():
    assert all((ROOT / "sample_data" / f).exists() for f in SAMPLES.values())


def upload(name: str, data: bytes, **state) -> AppTest:
    at = open_page("data_import", **state)
    at.file_uploader[0].set_value((name, data, "application/octet-stream")).run()
    return at


def test_upload_is_reviewed_before_it_is_used():
    at = upload("marks.csv", b"code;mark;day\n007;12,5;25/03/2026\n008;9,75;26/03/2026\n")
    assert not at.exception and at.session_state["dataset"] is None  # nothing is replaced without a click
    button(at, "Use this dataset").click().run()
    df = at.session_state["dataset"].df
    assert df["code"].tolist() == ["007", "008"] and df["mark"].tolist() == [12.5, 9.75] and df["day"].dt.month.tolist() == [3, 3]


def test_ambiguous_upload_is_resolved_by_the_user():
    at = upload("t.csv", b"v;w\n1,234;a\n5,678;b\n")
    assert any("ambiguous" in m.value for m in at.markdown)
    next(s for s in at.selectbox if s.label == "Decimal mark").select(",").run()
    button(at, "Use this dataset").click().run()
    assert at.session_state["dataset"].df["v"].tolist() == [1.234, 5.678]


@pytest.mark.parametrize("name, data", [("empty.csv", b"header,only\n"), ("broken.xlsx", b"zzz"), ("broken.json", b"{")])
def test_broken_upload_keeps_the_current_dataset(name, data):
    at = upload(name, data, dataset=load_sample("sales"))
    assert not at.exception and len(at.error) == 1 and at.session_state["dataset"].name == "sales.csv"


def test_invalid_type_conversion_is_listed_not_hidden():
    from pybi.core.loader import load
    at = open_page("cleaning", load("t.csv", b"a,b\n1,x\n2,y\nabc,z\n"))
    next(s for s in at.selectbox if s.label == "New type").select("numeric").run()
    assert not at.exception and any("1 value(s) do not fit" in w.value for w in at.warning)


def tabs_position(at: AppTest) -> int:
    """Place of the tabs on the page. If it changes, the browser goes back to the first tab."""
    return next(k for k, block in at.main.children.items() if block.type == "tab_container")


def test_open_tab_survives_a_disappearing_message():
    at = open_page("cleaning", load_sample("sales"))
    before = tabs_position(at)
    key = next(b.key for b in at.button if b.label == "Apply this step" and "_duplicates" in b.key)
    at.button(key=key).click().run()
    assert at.success and tabs_position(at) == before
    at.run()
    assert tabs_position(at) == before


def test_open_result_tab_survives_training():
    at = open_page("ml_studio", load_sample("education"))
    button(at, "Train the model").click().run()
    after_training = tabs_position(at)
    at.run()
    assert tabs_position(at) == after_training
