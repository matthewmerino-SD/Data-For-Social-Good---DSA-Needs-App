"""Builds the map features for each zoom level (plain Python, testable without Streamlit)."""

import pandas as pd

from . import geo
from .colors import NO_DATA, classify, color_for, legend
from .config import fmt_value


def _counts(row):
    """'1,234' households and people for the hover box."""
    def n(col):
        v = row.get(col) if hasattr(row, "get") else None
        return f"{int(v):,}" if v is not None and v == v else "0"
    return {"hh": n("households"), "ppl": n("people")}


def puma_layer(data, metric):
    vals = data.puma[metric.key]
    cls = classify(vals, metric.worse)
    feats = []
    for f in data.puma_geo["features"]:
        pid = f["properties"]["id"]
        v = vals.get(pid)
        feats.append(geo.make_feature(
            f, id=pid, kind="puma", name=data.name("puma", pid),
            value=fmt_value(v, metric.fmt), color=color_for(cls.get(pid)),
            **_counts(data.puma.loc[pid] if pid in data.puma.index else {})))
    bounds = geo.union_bbox(data.puma_bbox.values())
    return {"type": "FeatureCollection", "features": feats}, bounds, legend(vals, cls, metric.fmt)


def tract_layers(data, metric, puma_id, selected_tract=None, relative_to_puma=False, show_small=True):
    """Returns (tracts_in_puma, context_tracts, puma_outline, bounds, legend_items).

    Context tracts: neighbouring tracts (other PUMAs) whose box overlaps the zoomed view,
    drawn grey so the edge of the PUMA is visible; clicking one jumps to its PUMA.
    """
    t = data.tract
    in_puma = t.index[t["puma"] == puma_id]
    base = t.loc[in_puma] if relative_to_puma else t
    if not show_small:
        base = base[base["reliable"]]
    vals = base[metric.key]
    cls = classify(vals, metric.worse)

    puma_box = data.puma_bbox.get(puma_id) or geo.union_bbox(data.tract_bbox[i] for i in in_puma
                                                             if i in data.tract_bbox)
    view = geo.expand(puma_box, 0.08)

    main, context = [], []
    for f in data.tract_geo["features"]:
        tid = f["properties"]["id"]
        if tid in in_puma:
            row = t.loc[tid]
            small = not bool(row["reliable"])
            v = row[metric.key]
            color = NO_DATA if (small and not show_small) else color_for(cls.get(tid))
            main.append(geo.make_feature(
                f, id=tid, kind="tract", puma=puma_id, name=data.name("tract", tid),
                value=fmt_value(v, metric.fmt) + (" (small tract, low reliability)" if small else ""),
                color=color, selected=tid == selected_tract, **_counts(row)))
        elif tid in data.tract_bbox and geo.intersects(data.tract_bbox[tid], view):
            p = f["properties"].get("puma") or (t.at[tid, "puma"] if tid in t.index else None)
            if p is None or pd.isna(p):
                continue
            context.append(geo.make_feature(
                f, id=tid, kind="context", puma=p, name=data.name("tract", tid),
                value=f"In {data.name('puma', p)}: click to go there", color="#f0f0f0"))

    outline = [geo.make_feature(f, id=puma_id, kind="outline", name=data.name("puma", puma_id))
               for f in data.puma_geo["features"] if f["properties"]["id"] == puma_id]
    fc = lambda feats: {"type": "FeatureCollection", "features": feats}  # noqa: E731
    return fc(main), fc(context), fc(outline), puma_box, legend(vals, cls, metric.fmt)


def rank_text(data, level, area_id, metric):
    """e.g. '3rd most severe of 22 PUMAs'"""
    table = data.puma if level == "puma" else data.tract[data.tract["reliable"]]
    if area_id not in table.index or pd.isna(table.at[area_id, metric.key]):
        return ""
    r = table[metric.key].rank(ascending=(metric.worse == "low"), method="min")
    n = int(table[metric.key].notna().sum())
    k = int(r[area_id])
    suf = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    unit = "PUMAs" if level == "puma" else "tracts"
    return f"{k}{suf} most severe of {n} {unit}"
