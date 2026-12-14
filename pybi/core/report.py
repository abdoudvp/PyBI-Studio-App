"""Save, reload and check report configurations. No data is stored in them."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field

import pandas as pd

from pybi.core import charts, filters, metrics
from pybi.core.charts import ChartSpec
from pybi.core.filters import Filter
from pybi.core.metrics import KPI
from pybi.core.profiling import schema
from pybi.errors import PyBIError

VERSION = 1


@dataclass
class Report:
    """Layout and definitions of a report. Every item refers to columns by name."""

    title: str = "Untitled report"
    description: str = ""
    layout_columns: int = 2
    charts: list[ChartSpec] = field(default_factory=list)
    kpis: list[KPI] = field(default_factory=list)
    filters: list[Filter] = field(default_factory=list)


def to_json(report: Report, dataset_name: str, columns: dict[str, str]) -> str:
    content = {"pybi_report": VERSION, "dataset": {"name": dataset_name, "columns": columns}, **asdict(report)}
    return json.dumps(content, indent=2, ensure_ascii=False)


def from_json(text: str | bytes) -> tuple[Report, list[str]]:
    """Read a report file. Broken entries are skipped and reported one by one."""
    try:
        content = json.loads(text)
    except ValueError as exc:
        raise PyBIError(f"This is not a valid JSON file: {exc}") from exc
    if not isinstance(content, dict) or "pybi_report" not in content:
        raise PyBIError("This JSON file is not a PyBI report.")
    if content["pybi_report"] != VERSION:
        raise PyBIError(f"This report uses format {content['pybi_report']}. This version reads format {VERSION}.")

    skipped: list[str] = []

    def read(key: str, parse) -> list:
        items = []
        entries = content.get(key, [])
        if not isinstance(entries, list):
            skipped.append(f"The '{key}' section is not a list and was skipped.")
            return []
        for number, entry in enumerate(entries, start=1):
            try:
                items.append(parse(entry))
            except (PyBIError, TypeError, AttributeError) as exc:
                skipped.append(f"{key[:-1].capitalize()} {number} was skipped: {exc}")
        return items

    layout = content.get("layout_columns", 2)
    report = Report(
        title=str(content.get("title", "Untitled report")), description=str(content.get("description", "")),
        layout_columns=layout if layout in (1, 2, 3) else 2, charts=read("charts", charts.spec_from_dict),
        kpis=read("kpis", metrics.kpi_from_dict), filters=read("filters", filters.from_dict),
    )
    return report, skipped


def validate(report: Report, columns: dict[str, str]) -> list[str]:
    """Everything in the report that does not fit the current dataset."""
    found = []
    for spec in report.charts:
        name = spec.title or spec.kind
        found.extend(f"Chart '{name}': {p}" for p in charts.problems(spec, columns))
    found.extend(p for k in report.kpis if (p := metrics.kpi_problem(k, columns)))
    found.extend(p for f in report.filters if (p := filters.problem(f, columns)))
    return found


def keep_compatible(report: Report, df: pd.DataFrame) -> tuple[Report, list[str]]:
    """Split a report into what works with `df` and a list of what was removed."""
    columns = schema(df)
    removed = validate(report, columns)
    kept_filters = []
    for f in report.filters:
        if filters.problem(f, columns):
            continue
        if not filters.mask(df, f).any():
            removed.append(f"Filter on '{f.column}': no record of the new dataset matches it.")
            continue
        kept_filters.append(f)
    kept = Report(
        report.title, report.description, report.layout_columns,
        [s for s in report.charts if not charts.problems(s, columns)],
        [k for k in report.kpis if not metrics.kpi_problem(k, columns)], kept_filters,
    )
    return kept, removed


def to_html(report: Report, filtered: pd.DataFrame, full: pd.DataFrame, dataset_name: str, lineage: str) -> str:
    """One self-contained page that opens offline in any browser."""
    esc = html.escape
    cards = "".join(
        f"<div class='kpi'><span>{esc(k.label)}</span><strong>"
        f"{esc(metrics.format_value(metrics.compute(filtered, k.aggregation, k.column), k.decimals, k.unit))}</strong></div>"
        for k in report.kpis
    )
    blocks, script = [], True
    for spec in report.charts:
        try:
            result = charts.build(spec, filtered, full)
        except PyBIError as exc:
            blocks.append(f"<section><h2>{esc(spec.title or spec.kind)}</h2><p>{esc(str(exc))}</p></section>")
            continue
        figure = result.figure.to_html(full_html=False, include_plotlyjs=script, config={"displaylogo": False})
        script = False  # the plotting library is embedded once
        notes = "".join(f"<p class='note'>{esc(n)}</p>" for n in result.notes)
        blocks.append(f"<section>{figure}{notes}</section>")
    active = "; ".join(f.describe() for f in report.filters) or "none"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{esc(report.title)}</title><style>
body{{font-family:"Segoe UI",system-ui,sans-serif;margin:0;background:#f3f6f5;color:#12302b}}
main{{max-width:1280px;margin:auto;padding:32px 20px}} h1{{margin:0 0 8px}} .meta,.note{{color:#50625e;font-size:13px}}
.kpis{{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}} .kpi{{background:#fff;border-radius:8px;padding:14px 18px;min-width:150px}}
.kpi span{{display:block;font-size:13px;color:#50625e}} .kpi strong{{font-size:24px}}
.grid{{display:grid;gap:16px;grid-template-columns:repeat({report.layout_columns},minmax(0,1fr))}}
section{{background:#fff;border-radius:8px;padding:12px;min-width:0;break-inside:avoid}}
@media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><main><h1>{esc(report.title)}</h1><p>{esc(report.description)}</p>
<p class="meta">Data: {esc(dataset_name)}. {esc(lineage)}. Filters: {esc(active)}.</p>
<div class="kpis">{cards}</div><div class="grid">{''.join(blocks)}</div></main></body></html>"""
