"""Turn a chart specification into a validated Plotly figure.

`build` returns the figure, the exact table behind it, and notes about anything
that was grouped, limited or left out.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, fields

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pybi.core import metrics, parsing
from pybi.core.profiling import BOOLEAN, CATEGORICAL, DATETIME, NUMERIC, outlier_limits, quality_warnings, schema
from pybi.errors import PyBIError

KINDS = {
    "bar": "Compare groups", "line": "Follow a trend", "area": "Trend of a total and its parts",
    "pie": "Share of a whole", "donut": "Share of a whole", "treemap": "Share of a whole, many groups",
    "scatter": "Relation between two numbers", "histogram": "Distribution of one number",
    "box": "Compare distributions", "violin": "Shape of distributions", "heatmap": "All correlations at once",
}
AGGREGATED = {"bar", "line", "area", "pie", "donut", "treemap"}
PARTS_OF_WHOLE = {"area", "pie", "donut", "treemap"}
ADDITIVE = ("sum", metrics.COUNT_ROWS, "count values")  # results that can be stacked or summed
GROUPS = {CATEGORICAL, BOOLEAN}
# Column types accepted for each role. A missing role means the chart does not use it.
ROLES: dict[str, dict[str, set[str]]] = {
    "bar": {"x": {*GROUPS, NUMERIC, DATETIME}, "color": GROUPS},
    "line": {"x": {DATETIME, NUMERIC}, "color": GROUPS},
    "area": {"x": {DATETIME, NUMERIC}, "color": GROUPS},
    "pie": {"x": GROUPS}, "donut": {"x": GROUPS}, "treemap": {"x": GROUPS, "color": GROUPS},
    "scatter": {"x": {NUMERIC}, "y": {NUMERIC}, "color": GROUPS},
    "histogram": {"x": {NUMERIC}},
    "box": {"y": {NUMERIC}, "color": GROUPS}, "violin": {"y": {NUMERIC}, "color": GROUPS},
    "heatmap": {},
}
# Colour-blind-safe order, checked for neighbouring colours. Never extended or cycled.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#257de0"]]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
MAX_SLICES = 7
MAX_POINTS = 20_000


@dataclass(frozen=True)
class ChartSpec:
    """Everything needed to redraw a chart. Contains no data."""

    kind: str
    x: str | None = None
    y: str | None = None
    color: str | None = None
    aggregation: str = metrics.COUNT_ROWS
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    unit: str = ""
    grain: str | None = None
    sort: str = "value"  # value or name
    top_n: int = 20
    bins: int = 30
    orientation: str = "auto"  # auto, vertical or horizontal
    stacked: bool = False
    trend: bool = False
    columns: tuple[str, ...] = ()  # heatmap only
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class ChartResult:
    figure: go.Figure
    data: pd.DataFrame
    notes: list[str]


def spec_from_dict(data: dict) -> ChartSpec:
    """Rebuild a spec from JSON, checking the type of every setting."""
    if not isinstance(data, dict) or data.get("kind") not in KINDS:
        raise PyBIError("A chart has no valid type.")
    known = {f.name: f for f in fields(ChartSpec)}
    clean = {k: v for k, v in data.items() if k in known and v is not None}
    try:
        for name in ("top_n", "bins"):
            if name in clean:
                clean[name] = max(1, min(500, int(clean[name])))
        for name in ("stacked", "trend"):
            if name in clean:
                clean[name] = bool(clean[name])
        clean["columns"] = tuple(str(c) for c in clean.get("columns", ()))
    except (TypeError, ValueError) as exc:
        raise PyBIError(f"Chart '{data.get('title', '')}' has invalid settings: {exc}") from exc
    for name in ("x", "y", "color", "aggregation", "title", "x_label", "y_label", "unit", "grain", "id"):
        if name in clean:
            clean[name] = str(clean[name])
    return ChartSpec(**clean)


def problems(spec: ChartSpec, columns: dict[str, str]) -> list[str]:
    """List every reason this chart cannot be drawn with these columns."""
    if spec.kind not in KINDS:
        return [f"Unknown chart type '{spec.kind}'."]
    found, roles = [], ROLES[spec.kind]
    for role, accepted in roles.items():
        name = getattr(spec, role)
        if not name:
            if role != "color":
                found.append(f"Choose a column for {role.upper()}.")
        elif name not in columns:
            found.append(f"Column '{name}' does not exist in this dataset.")
        elif columns[name] not in accepted:
            found.append(f"'{name}' is {columns[name]}. A {spec.kind} chart needs {' or '.join(sorted(accepted))} for {role.upper()}.")
    if spec.color and spec.color == spec.x and "x" in roles:
        found.append("X and colour use the same column. Choose another colour column.")
    if spec.kind in AGGREGATED:
        try:
            metrics.check(spec.aggregation, spec.y, columns)
        except PyBIError as exc:
            found.append(str(exc))
        if spec.kind in PARTS_OF_WHOLE and spec.aggregation not in ADDITIVE:
            found.append(f"'{spec.aggregation}' values cannot be added up, so a {spec.kind} chart would mislead. Use a bar chart.")
        if spec.grain and spec.grain not in metrics.DATE_GRAINS:
            found.append(f"Unknown date grouping '{spec.grain}'.")
    if spec.kind == "heatmap":
        gone = [c for c in spec.columns if c not in columns]
        found.extend(f"Column '{c}' does not exist in this dataset." for c in gone)
        found.extend(f"'{c}' is not numeric." for c in spec.columns if c in columns and columns[c] != NUMERIC)
        if len(spec.columns) < 2:
            found.append("Choose at least two numeric columns.")
    return found


def build(spec: ChartSpec, df: pd.DataFrame, reference: pd.DataFrame | None = None) -> ChartResult:
    """Draw a chart. `reference` is the unfiltered table, so colours stay stable."""
    found = problems(spec, schema(df))
    if found:
        raise PyBIError(" ".join(dict.fromkeys(found)))
    if df.empty:
        raise PyBIError("No records match the current filters.")
    notes: list[str] = []
    draw = {
        "bar": _bar, "line": _line, "area": _line, "pie": _pie, "donut": _pie, "treemap": _treemap,
        "scatter": _scatter, "histogram": _histogram, "box": _box, "violin": _violin, "heatmap": _heatmap,
    }[spec.kind]
    colors: dict[str, str] = {}
    if spec.color and "color" in ROLES[spec.kind]:
        df, colors = _limit_colors(df, spec.color, reference if reference is not None else df, notes)
    figure, data = draw(spec, df, colors, notes)
    _style(figure, spec)
    return ChartResult(figure, data, notes)


# --------------------------------------------------------------------- helpers
def default_title(spec: ChartSpec) -> str:
    if spec.kind == "heatmap":
        return "Correlation between numeric columns"
    if spec.kind == "scatter":
        return f"{spec.y} against {spec.x}"
    if spec.kind == "histogram":
        return f"Distribution of {spec.x}"
    if spec.kind in ("box", "violin"):
        return f"Distribution of {spec.y}" + (f" by {spec.color}" if spec.color else "")
    by = f"{spec.x} ({spec.grain})" if spec.grain else spec.x
    label = metrics.measure_label(spec.aggregation, spec.y)
    return f"{label[0].upper()}{label[1:]} by {by}" + (f" and {spec.color}" if spec.color else "")


def _style(fig: go.Figure, spec: ChartSpec) -> None:
    fig.update_layout(
        title={"text": spec.title or default_title(spec), "x": 0, "xref": "container", "xanchor": "left",
               "pad": {"l": 12}, "font": {"size": 15, "color": INK}},
        font={"family": "Segoe UI, system-ui, sans-serif", "size": 12, "color": MUTED},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        margin={"l": 40, "r": 40, "t": 92, "b": 48} if spec.kind in ("pie", "donut") else {"l": 12, "r": 16, "t": 52, "b": 12},
        legend={"title_text": "", "orientation": "h", "yref": "container", "y": 0.01, "yanchor": "bottom", "x": 0}, hoverlabel={"font_size": 12},
        height=fig.layout.height or 400,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor="#c2c2c2", zerolinecolor="#c2c2c2", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#c2c2c2", automargin=True)


def _with_unit(label: str, unit: str) -> str:
    return f"{label} ({unit})" if unit else label


def _limit_colors(df: pd.DataFrame, column: str, reference: pd.DataFrame, notes: list[str]):
    """Give each group a fixed colour. Beyond 8 groups, merge the smallest ones."""
    labels = metrics.group_key(reference[column])
    ranked = labels.value_counts()
    groups = sorted(ranked.index)
    out = df.copy()
    out[column] = metrics.group_key(df[column])
    if len(groups) > len(PALETTE):
        kept = sorted(ranked.index[: len(PALETTE) - 1])
        other = f"Other ({len(groups) - len(kept)} groups)"
        out[column] = out[column].where(out[column].isin(kept), other)
        notes.append(f"'{column}' has {len(groups)} groups. The {len(kept)} largest have a colour; the rest are merged.")
        groups = [*kept, other]
    return out, dict(zip(groups, PALETTE))


def _period_label(stamp, grain: str | None) -> str:
    if pd.isna(stamp):
        return metrics.MISSING_LABEL
    if grain == "year":
        return f"{stamp.year}"
    if grain == "quarter":
        return f"{stamp.year} Q{stamp.quarter}"
    if grain == "month":
        return stamp.strftime("%Y-%m")
    return parsing.label_text(stamp)


def _aggregate(spec: ChartSpec, df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    grains = {spec.x: spec.grain} if spec.grain else {}
    return metrics.aggregate(df, by, spec.aggregation, spec.y, grains)


def _drop_undefined(table: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    empty = table.iloc[:, -1].isna()
    if empty.any():
        notes.append(f"{int(empty.sum())} group(s) have no value to show.")
    return table[~empty]


# ---------------------------------------------------------------------- charts
def _bar(spec, df, colors, notes):
    by = [spec.x] + ([spec.color] if spec.color else [])
    table = _drop_undefined(_aggregate(spec, df, by), notes)
    if table.empty:
        raise PyBIError("There is no value to draw with this selection.")
    value = table.columns[-1]
    ranking = _aggregate(spec, df, [spec.x]).dropna(subset=[value])
    is_time = pd.api.types.is_datetime64_any_dtype(ranking[spec.x])
    if spec.sort == "value" and not is_time:
        ranking = ranking.sort_values(value, ascending=False, kind="stable")
    if len(ranking) > spec.top_n:
        what = "latest" if is_time else "first" if spec.sort == "name" else "highest"
        notes.append(f"Showing the {spec.top_n} {what} of {len(ranking)} groups. The others are not drawn.")
        ranking = ranking.tail(spec.top_n) if is_time else ranking.head(spec.top_n)

    def label(v):
        return _period_label(v, spec.grain) if is_time else metrics.MISSING_LABEL if pd.isna(v) else parsing.label_text(v)

    order = [label(v) for v in ranking[spec.x]]
    table = table.assign(**{spec.x: [label(v) for v in table[spec.x]]})
    table = table[table[spec.x].isin(order)]
    horizontal = spec.orientation == "horizontal" or (
        spec.orientation == "auto" and not is_time and (max(map(len, order)) > 14 or len(order) > 12)
    )
    stacked = spec.stacked and spec.aggregation in ADDITIVE
    if spec.stacked and not stacked:
        notes.append(f"'{spec.aggregation}' values cannot be stacked, so the bars are side by side.")
    axes = {"x": value, "y": spec.x, "orientation": "h"} if horizontal else {"x": spec.x, "y": value}
    fig = px.bar(table, **axes, color=spec.color, color_discrete_map=colors, category_orders={spec.x: order},
                 barmode="stack" if stacked else "group", color_discrete_sequence=PALETTE)
    fig.update_traces(marker_line={"width": 1, "color": "#ffffff"})
    group_axis, value_axis = (fig.update_yaxes, fig.update_xaxes) if horizontal else (fig.update_xaxes, fig.update_yaxes)
    group_axis(type="category", title=spec.x_label or spec.x, showgrid=False)
    value_axis(title=_with_unit(spec.y_label or value, spec.unit))
    if not spec.color and len(order) <= 12:
        fig.update_traces(texttemplate="%{x:,.4~g}" if horizontal else "%{y:,.4~g}", textposition="outside", cliponaxis=False)
    if horizontal and len(order) > 12:
        fig.update_layout(height=min(900, 140 + 24 * len(order)))
    return fig, table


def _line(spec, df, colors, notes):
    absent = int(df[spec.x].isna().sum())
    if absent:
        notes.append(f"{absent:,} record(s) have no '{spec.x}' and are not drawn.")
        df = df[df[spec.x].notna()]
    if df.empty:
        raise PyBIError(f"'{spec.x}' has no values to draw.")
    table = _aggregate(spec, df, [spec.x] + ([spec.color] if spec.color else []))
    value = table.columns[-1]
    drawn = table
    if spec.grain:  # show periods without data as gaps instead of joining over them
        freq = metrics.DATE_GRAINS[spec.grain]
        every = pd.period_range(table[spec.x].min(), table[spec.x].max(), freq=freq).start_time
        gaps = len(every) - table[spec.x].nunique()
        if gaps:
            notes.append(f"{gaps} {spec.grain}(s) have no record. They appear as gaps, not as zero.")
        groups = [(None, table)] if not spec.color else table.groupby(spec.color, sort=True)
        drawn = pd.concat([
            g.set_index(spec.x).reindex(every).rename_axis(spec.x).reset_index().assign(**({spec.color: k} if spec.color else {}))
            for k, g in groups
        ])
    drawer = px.area if spec.kind == "area" else px.line
    if spec.kind == "area" and (table[value] < 0).any():
        raise PyBIError("An area chart cannot stack negative values. Use a line chart.")
    fig = drawer(drawn, x=spec.x, y=value, color=spec.color, color_discrete_map=colors, color_discrete_sequence=PALETTE)
    fig.update_traces(line_width=2, mode="lines+markers" if table[spec.x].nunique() <= 60 else "lines", marker_size=6)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title=spec.x_label or spec.x, showgrid=False)
    fig.update_yaxes(title=_with_unit(spec.y_label or value, spec.unit))
    return fig, table


def _shares(spec, df, notes):
    table = _drop_undefined(_aggregate(spec, df, [spec.x]), notes)
    value = table.columns[-1]
    if (table[value] < 0).any():
        raise PyBIError("Shares need positive values, but some groups are negative. Use a bar chart.")
    if table.empty or table[value].sum() == 0:
        raise PyBIError("All groups are zero, so there is no share to show.")
    return table.sort_values(value, ascending=False, kind="stable"), value


def _pie(spec, df, colors, notes):
    table, value = _shares(spec, df, notes)
    drawn = table
    if len(table) > MAX_SLICES:
        rest = table.iloc[MAX_SLICES - 1:]
        notes.append(f"The {len(rest)} smallest of {len(table)} groups are merged. The data table lists them all.")
        other = pd.DataFrame({spec.x: [f"Other ({len(rest)} groups)"], value: [rest[value].sum()]})
        drawn = pd.concat([table.iloc[: MAX_SLICES - 1], other])
    fig = go.Figure(go.Pie(
        labels=drawn[spec.x], values=drawn[value], hole=0.55 if spec.kind == "donut" else 0, sort=False,
        direction="clockwise", textinfo="label+percent", textposition="outside", showlegend=False,
        marker={"colors": PALETTE, "line": {"color": "#ffffff", "width": 2}},
        hovertemplate="%{label}<br>%{value:,} " + spec.unit + "<br>%{percent}<extra></extra>",
    ))
    return fig, table


def _treemap(spec, df, colors, notes):
    if not spec.color:
        table, value = _shares(spec, df, notes)
        fig = px.treemap(table, path=[spec.x], values=value, color_discrete_sequence=[PALETTE[0]])
    else:
        _shares(spec, df, notes)
        table = _drop_undefined(_aggregate(spec, df, [spec.color, spec.x]), notes)
        value = table.columns[-1]
        if (table[value] < 0).any():
            raise PyBIError("Shares need positive values, but some groups are negative. Use a bar chart.")
        fig = px.treemap(table, path=[spec.color, spec.x], values=value, color=spec.color, color_discrete_map=colors)
    fig.update_traces(textinfo="label+percent root", marker_line={"width": 2, "color": "#ffffff"})
    return fig, table


def _scatter(spec, df, colors, notes):
    if spec.x == spec.y:
        raise PyBIError("X and Y are the same column. Choose two different ones.")
    table = df[list(dict.fromkeys([spec.x, spec.y] + ([spec.color] if spec.color else [])))]
    complete = table.dropna(subset=[spec.x, spec.y])
    if len(complete) < len(table):
        notes.append(f"{len(table) - len(complete):,} record(s) lack X or Y and are not drawn.")
    if complete.empty:
        raise PyBIError("No record has both X and Y.")
    drawn = complete
    if len(complete) > MAX_POINTS:
        drawn = complete.sample(MAX_POINTS, random_state=0)
        notes.append(f"Drawing a random {MAX_POINTS:,} of {len(complete):,} points. The trend line uses all of them.")
    fig = px.scatter(drawn, x=spec.x, y=spec.y, color=spec.color, symbol=spec.color, color_discrete_map=colors,
                     color_discrete_sequence=PALETTE, opacity=0.75, render_mode="auto")
    fig.update_traces(marker={"size": 8, "line": {"width": 1, "color": "#ffffff"}})
    if spec.trend:
        fitted = trend(complete[spec.x], complete[spec.y])
        if fitted is None:
            notes.append("No trend line: X or Y does not vary.")
        else:
            slope, intercept, r = fitted
            ends = np.array([complete[spec.x].min(), complete[spec.x].max()])
            fig.add_scatter(x=ends, y=slope * ends + intercept, mode="lines", line={"color": INK, "width": 2, "dash": "dash"},
                            name=f"Trend: y = {slope:.4g}x + {intercept:.4g}, R² = {r * r:.3f}", showlegend=True)
    fig.update_xaxes(title=spec.x_label or spec.x)
    fig.update_yaxes(title=_with_unit(spec.y_label or spec.y, spec.unit))
    return fig, complete


def trend(x: pd.Series, y: pd.Series) -> tuple[float, float, float] | None:
    """Least-squares line: slope, intercept and Pearson r. None if undefined."""
    dx, dy = x.astype(float) - x.mean(), y.astype(float) - y.mean()
    sxx, syy, sxy = float((dx * dx).sum()), float((dy * dy).sum()), float((dx * dy).sum())
    if sxx == 0 or syy == 0:
        return None
    slope = sxy / sxx
    return slope, float(y.mean() - slope * x.mean()), sxy / (sxx * syy) ** 0.5


def _histogram(spec, df, colors, notes):
    values = df[spec.x].dropna().astype(float)
    if len(values) < len(df):
        notes.append(f"{len(df) - len(values):,} missing value(s) are not drawn.")
    if values.empty:
        raise PyBIError(f"'{spec.x}' has no values to draw.")
    bins: int | np.ndarray = spec.bins
    if (values % 1 == 0).all() and values.max() - values.min() < spec.bins:
        bins = np.arange(values.min() - 0.5, values.max() + 1)  # fixed widths would create false gaps
        notes.append("Whole numbers: one bar for each value.")
    counts, edges = np.histogram(values, bins=bins)
    table = pd.DataFrame({"From": edges[:-1], "To": edges[1:], "Number of rows": counts})
    fig = go.Figure(go.Bar(
        x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges), customdata=table[["From", "To"]],
        marker={"color": PALETTE[0], "line": {"width": 1, "color": "#ffffff"}},
        hovertemplate="%{customdata[0]:,.4g} to %{customdata[1]:,.4g}<br>%{y:,} rows<extra></extra>",
    ))
    fig.update_xaxes(title=_with_unit(spec.x_label or spec.x, spec.unit), showgrid=False)
    fig.update_yaxes(title=spec.y_label or "Number of rows")
    return fig, table


def _distribution_groups(spec, df, notes):
    present = df[df[spec.y].notna()]
    if len(present) < len(df):
        notes.append(f"{len(df) - len(present):,} missing value(s) are not drawn.")
    if present.empty:
        raise PyBIError(f"'{spec.y}' has no values to draw.")
    return present.groupby(spec.color, sort=True)[spec.y] if spec.color else [(spec.y, present[spec.y])]


def _box(spec, df, colors, notes):
    """Quartiles are computed here so they match the profile page exactly."""
    fig, rows = go.Figure(), []
    for name, values in _distribution_groups(spec, df, notes):
        low, high = outlier_limits(values)
        inside = values[values.between(low, high)]
        outside = values[~values.between(low, high)]
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        color = colors.get(name, PALETTE[0])
        fig.add_box(x=[name], q1=[q1], median=[median], q3=[q3], lowerfence=[inside.min()], upperfence=[inside.max()],
                    mean=[values.mean()], name=str(name), marker_color=color, showlegend=False)
        if len(outside):
            drawn = outside if len(outside) <= 2000 else outside.sample(2000, random_state=0)
            if len(drawn) < len(outside):
                notes.append(f"'{name}': drawing 2,000 of {len(outside):,} outliers.")
            fig.add_scatter(x=[name] * len(drawn), y=drawn, mode="markers", marker={"color": color, "size": 5, "opacity": 0.6},
                            name=f"{name} outliers", showlegend=False)
        rows.append({"Group": name, "Count": len(values), "Lower whisker": inside.min(), "25%": q1, "Median": median,
                     "75%": q3, "Upper whisker": inside.max(), "Mean": values.mean(), "Outliers": len(outside)})
    fig.update_xaxes(title=spec.x_label or spec.color or "", showgrid=False, type="category")
    fig.update_yaxes(title=_with_unit(spec.y_label or spec.y, spec.unit))
    return fig, pd.DataFrame(rows)


def _violin(spec, df, colors, notes):
    fig, rows = go.Figure(), []
    for name, values in _distribution_groups(spec, df, notes):
        fig.add_violin(y=values, name=str(name), line_color=colors.get(name, PALETTE[0]), points=False, showlegend=False)
        rows.append({"Group": name, "Count": len(values), "Min": values.min(), "Median": values.median(), "Max": values.max()})
    notes.append("The outline is a smoothed estimate and can extend past the real minimum and maximum.")
    fig.update_xaxes(title=spec.x_label or spec.color or "", showgrid=False)
    fig.update_yaxes(title=_with_unit(spec.y_label or spec.y, spec.unit))
    return fig, pd.DataFrame(rows)


def _heatmap(spec, df, colors, notes):
    names = list(dict.fromkeys(spec.columns))
    table = df[names].corr(method="pearson", min_periods=3)
    if table.isna().any(axis=None):
        notes.append("Empty cells: the column does not vary or has fewer than 3 complete pairs.")
    notes.append("Pearson correlation measures straight-line relations only, and does not prove a cause.")
    fig = go.Figure(go.Heatmap(
        z=table.to_numpy(), x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING, xgap=2, ygap=2,
        texttemplate="%{z:.2f}" if len(names) <= 12 else None, colorbar={"title": "r", "thickness": 12},
        hovertemplate="%{y} and %{x}<br>r = %{z:.3f}<extra></extra>",
    ))
    fig.update_xaxes(type="category")
    fig.update_yaxes(autorange="reversed", type="category")
    return fig, table.rename_axis("Column").reset_index()


# ----------------------------------------------------------------- suggestions
def suggest(df: pd.DataFrame, limit: int = 6) -> list[ChartSpec]:
    """Propose charts from column types alone. No column name is ever assumed."""
    identifiers = {w.column for w in quality_warnings(df) if "identifier" in w.message or "single value" in w.message}
    columns = {c: t for c, t in schema(df).items() if c not in identifiers and df[c].notna().any()}
    numbers = [c for c, t in columns.items() if t == NUMERIC and df[c].nunique() > 2]
    groups = [c for c, t in columns.items() if t in GROUPS and 2 <= df[c].nunique() <= 20]
    dates = [c for c, t in columns.items() if t == DATETIME]
    out: list[ChartSpec] = []
    if dates and numbers:
        days = (df[dates[0]].max() - df[dates[0]].min()).days
        grain = "month" if days > 120 else "week" if days > 45 else "day" if days > 3 else None
        out.append(ChartSpec("line", x=dates[0], y=numbers[0], aggregation="mean", grain=grain))
    if groups and numbers:
        out.append(ChartSpec("bar", x=groups[0], y=numbers[0], aggregation="mean"))
        out.append(ChartSpec("box", y=numbers[0], color=groups[0]))
    if len(numbers) >= 2:
        pairs = df[numbers].corr(min_periods=3).abs()
        pairs = pairs.where(np.triu(np.ones(pairs.shape, dtype=bool), k=1)).stack().dropna()
        if len(pairs):
            x, y = pairs.idxmax()
            out.append(ChartSpec("scatter", x=x, y=y, trend=True))
    small = [c for c in groups if df[c].nunique() <= 6]
    if small:
        out.append(ChartSpec("donut", x=small[-1]))
    if numbers:
        out.append(ChartSpec("histogram", x=numbers[0]))
    if len(numbers) >= 3:
        out.append(ChartSpec("heatmap", columns=tuple(numbers[:12])))
    return out[:limit]
