"""Severity color scale: 5 quantile classes, light (less severe) to dark red (more severe)."""

import numpy as np
import pandas as pd

from .config import fmt_value

PALETTE = ["#fef0d9", "#fdcc8a", "#fc8d59", "#e34a33", "#b30000"]
NO_DATA = "#d9d9d9"
LABELS = ["Least severe", "Low", "Middle", "High", "Most severe"]


def classify(values: pd.Series, worse: str = "high", k: int = 5) -> pd.Series:
    """Severity class 0..k-1 by quantile rank (0 = least severe). NaN stays NaN."""
    v = values.astype(float)
    if worse == "low":
        v = -v
    pct = v.rank(pct=True, method="average")
    cls = np.ceil(pct * k) - 1
    return cls.clip(0, k - 1)


def color_for(cls):
    if cls is None or (isinstance(cls, float) and np.isnan(cls)):
        return NO_DATA
    return PALETTE[int(cls)]


def legend(values: pd.Series, classes: pd.Series, fmt: str):
    """List of (color, label, value range) from least to most severe."""
    out = []
    for c in range(len(PALETTE)):
        v = values[classes == c]
        if v.empty:
            continue
        rng = f"{fmt_value(v.min(), fmt)} to {fmt_value(v.max(), fmt)}"
        out.append((PALETTE[c], LABELS[c], rng))
    return out


def legend_html(items, title):
    rows = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:14px;white-space:nowrap">'
        f'<span style="width:14px;height:14px;background:{c};border:1px solid #999;margin-right:6px"></span>'
        f'<span style="font-size:0.85rem"><b>{lab}</b> {rng}</span></span>'
        for c, lab, rng in items)
    return f'<div style="margin-top:4px"><div style="font-size:0.8rem;color:#666">{title}</div>{rows}</div>'
