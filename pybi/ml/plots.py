"""Diagnostic figures for trained models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

from pybi.core.charts import GRID, INK, MUTED, PALETTE
from pybi.ml.training import TrainingRun

_MARKER = {"color": PALETTE[0], "size": 8, "opacity": 0.7, "line": {"width": 1, "color": "#ffffff"}}
_GUIDE = {"color": INK, "width": 1.5, "dash": "dash"}


def _base(title: str, x: str, y: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title={"text": title, "x": 0, "xref": "container", "pad": {"l": 12}, "font": {"size": 15, "color": INK}},
        font={"family": "Segoe UI, system-ui, sans-serif", "size": 12, "color": MUTED}, paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff", margin={"l": 12, "r": 16, "t": 48, "b": 12}, height=380, showlegend=False,
    )
    fig.update_xaxes(title=x, gridcolor=GRID, zerolinecolor="#c2c2c2", automargin=True)
    fig.update_yaxes(title=y, gridcolor=GRID, zerolinecolor="#c2c2c2", automargin=True)
    return fig


def actual_vs_predicted(run: TrainingRun) -> go.Figure:
    fig = _base("Actual and predicted (dashed line = perfect)", "Actual", "Predicted")
    ends = [min(run.actual.min(), run.predicted.min()), max(run.actual.max(), run.predicted.max())]
    fig.add_scattergl(x=run.actual, y=run.predicted, mode="markers", marker=_MARKER,
                      hovertemplate="actual %{x:,.4g}<br>predicted %{y:,.4g}<extra></extra>")
    fig.add_scatter(x=ends, y=ends, mode="lines", line=_GUIDE, hoverinfo="skip")
    return fig


def residuals(run: TrainingRun) -> go.Figure:
    fig = _base("Errors (a visible pattern means something was missed)", "Predicted", "Actual - predicted")
    fig.add_scattergl(x=run.predicted, y=run.actual - run.predicted, mode="markers", marker=_MARKER,
                      hovertemplate="predicted %{x:,.4g}<br>error %{y:,.4g}<extra></extra>")
    fig.add_hline(y=0, line=_GUIDE)
    return fig


def confusion(run: TrainingRun) -> go.Figure:
    matrix = confusion_matrix(run.actual, run.predicted, labels=run.classes)
    fig = _base("Confusion matrix (number of test rows)", "Predicted class", "Actual class")
    fig.add_heatmap(
        z=matrix, x=run.classes, y=run.classes, colorscale=[[0, "#eef5fe"], [1, "#1757ac"]], showscale=False, xgap=2, ygap=2,
        texttemplate="%{z}", textfont={"size": 15}, hovertemplate="actual %{y}<br>predicted %{x}<br>%{z} rows<extra></extra>",
    )
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    return fig


def roc(run: TrainingRun) -> go.Figure:
    false_rate, true_rate = run.roc
    fig = _base(f"ROC curve (AUC = {run.metrics['ROC AUC']:.3f})", "False positive rate", "True positive rate")
    fig.add_scatter(x=false_rate, y=true_rate, mode="lines", line={"color": PALETTE[0], "width": 2})
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=_GUIDE, hoverinfo="skip")
    return fig


def importance(table: pd.DataFrame, score: str) -> go.Figure:
    shown = table.head(15).iloc[::-1]
    fig = _base(f"Drop in {score} when a predictor is shuffled", f"Drop in {score}", "")
    fig.add_bar(x=shown["Score drop"], y=shown["Predictor"], orientation="h", marker_color=PALETTE[0],
                error_x={"array": np.asarray(shown["Spread"]), "color": MUTED, "thickness": 1})
    fig.update_yaxes(type="category", showgrid=False)
    return fig
