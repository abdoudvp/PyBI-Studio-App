"""Short factual observations. Each one is a computed fact, never an interpretation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pybi.core.metrics import group_key
from pybi.core.profiling import BOOLEAN, CATEGORICAL, NUMERIC, columns_of, quality_warnings


def correlations(df: pd.DataFrame, minimum: float = 0.5, min_pairs: int = 10) -> list[tuple[str, str, float, int]]:
    """Strongest Pearson correlations: (column, column, r, complete pairs)."""
    names = columns_of(df, NUMERIC)
    if len(names) < 2:
        return []
    matrix = df[names].corr(min_periods=min_pairs)
    filled = df[names].notna().to_numpy(dtype=int)
    pairs = filled.T @ filled
    found = [
        (names[i], names[j], float(matrix.iat[i, j]), int(pairs[i, j]))
        for i, j in zip(*np.triu_indices(len(names), k=1))
        if abs(matrix.iat[i, j]) >= minimum
    ]
    return sorted(found, key=lambda item: -abs(item[2]))


def observations(df: pd.DataFrame, limit: int = 8) -> list[str]:
    skip = {w.column for w in quality_warnings(df) if "identifier" in w.message or "single value" in w.message}
    useful = df.drop(columns=[c for c in skip if c in df.columns])
    out = []
    for a, b, r, n in correlations(useful)[:3]:
        direction = "rise together" if r > 0 else "move in opposite directions"
        out.append(f"**{a}** and **{b}** {direction} (r = {r:.2f} over {n:,} records). This does not prove a cause.")
    for name in columns_of(useful, NUMERIC):
        series = useful[name].dropna()
        skew = series.skew() if len(series) > 10 else 0
        if abs(skew) >= 1:
            out.append(
                f"**{name}** is stretched towards {'high' if skew > 0 else 'low'} values (skewness {skew:.1f}): "
                f"mean {series.mean():,.4g}, median {series.median():,.4g}."
            )
    for name in columns_of(useful, CATEGORICAL, BOOLEAN):
        shares = group_key(useful[name]).value_counts(normalize=True)
        if len(shares) > 1 and shares.iloc[0] >= 0.7:
            out.append(f"**{name}** is mostly '{shares.index[0]}' ({shares.iloc[0]:.0%} of rows).")
    return out[:limit]
