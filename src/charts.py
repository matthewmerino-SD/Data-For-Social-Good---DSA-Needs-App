"""Plotly figures used across pages."""

import plotly.express as px
import plotly.graph_objects as go

from .colors import PALETTE
from .config import COMPONENTS, METRIC, TIER_COLORS, TIERS, fmt_value

EXTRA_LABELS = {"below_225fpl": "Share below 225% of poverty line",
                "pct_short_shrunk": "Share below budget (small tracts stabilised)", "group": "Group"}
FONT = dict(family="Inter, Segoe UI, sans-serif", size=13)


def wrap(text, width=26):
    """Break a long label onto lines of about `width` characters (Plotly uses <br>)."""
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "<br>".join(lines)


def _layout(fig, height=320, **kw):
    """Shared look. Titles wrap and axes grow their margins so no text is cut off."""
    title = kw.pop("title", None)
    if title is not None:
        text = title.get("text", "") if isinstance(title, dict) else str(title)
        wrapped = wrap(text, 52)
        kw["title"] = dict(text=wrapped, x=0, xanchor="left", font=dict(size=14))
        top = 40 + 18 * wrapped.count("<br>")
    else:
        top = 12
    fig.update_layout(height=height + (top - 34 if top > 34 else 0), margin=dict(l=8, r=24, t=top + 8, b=10),
                      font=FONT, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", **kw)
    fig.update_xaxes(automargin=True, title_font=dict(size=12), title_standoff=8)
    fig.update_yaxes(automargin=True, title_font=dict(size=12), title_standoff=8)
    return fig


def cat_labels(names, width=34):
    """Wrapped category labels plus the row height (px) they need so neighbours never overlap."""
    labels = [wrap(n, width) for n in names]
    lines = max([l.count("<br>") + 1 for l in labels] or [1])
    return labels, max(30, 16 * lines + 12)


def tier_bar(tiers, title="Households by need tier"):
    """Single stacked horizontal bar of tier shares."""
    total = tiers.sum() or 1
    fig = go.Figure()
    for tier, color in zip(TIERS, TIER_COLORS):
        n = float(tiers.get(tier, 0))
        fig.add_bar(y=[""], x=[n / total], name=tier, orientation="h", marker_color=color,
                    hovertemplate=f"{tier}: {n:,.0f} households (%{{x:.1%}})<extra></extra>")
    # reference marks: half of households, and where "below budget" starts (Short + Extreme + Crisis)
    below = sum(float(tiers.get(t, 0)) for t in TIERS[2:]) / total
    fig.add_vline(x=0.5, line=dict(color="#555", width=1, dash="dot"))
    fig.add_vline(x=1 - below, line=dict(color="#1f2328", width=2))
    fig.add_annotation(x=1 - below, y=1, yref="paper", yanchor="bottom", xanchor="left", showarrow=False,
                       text=f"<b>{below:.0%} below budget →</b>", font=dict(size=12, color="#b30000"), xshift=4)
    fig.update_layout(barmode="stack",
                      xaxis=dict(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1],
                                 ticktext=["0%", "25%", "50%<br>half of households", "75%", "100%"],
                                 ticks="outside", ticklen=6, tickfont=dict(size=11), showgrid=False),
                      yaxis=dict(showticklabels=False),
                      legend=dict(orientation="h", y=-0.55, yanchor="top", x=0, font=dict(size=11),
                                  traceorder="normal"))
    return _layout(fig, height=250, title=dict(text=title, font=dict(size=14)))


def budget_bar(row, title="Where the budget goes"):
    labels = [lab for _, lab in COMPONENTS]
    clean = lambda v: 0 if v is None or v != v else v  # noqa: E731  (NaN -> 0 for empty segments)
    shares = [clean(row.get(f"share_{s}", 0)) for s, _ in COMPONENTS]
    dollars = [clean(row.get(f"avg_{s}", 0)) for s, _ in COMPONENTS]
    fig = go.Figure(go.Bar(
        x=shares, y=labels, orientation="h", marker_color="#e34a33",
        customdata=dollars, text=[f"{s:.0%}" for s in shares], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%} of budget<br>avg $%{customdata:,.0f}/month<extra></extra>"))
    fig.update_layout(xaxis=dict(tickformat=".0%", range=[0, (max(shares) or 1) * 1.25]),
                      yaxis=dict(autorange="reversed"))
    return _layout(fig, height=300, title=dict(text=title, font=dict(size=14)))


def ranking_bar(df, metric_key, highlight=None, top_n=None, title=None):
    m = METRIC[metric_key]
    d = df.dropna(subset=[metric_key]).sort_values(metric_key, ascending=(m.worse == "low"))
    if top_n:
        d = d.head(top_n)
    colors = ["#b30000" if i == highlight else "#fc8d59" for i in d.index]
    labels, row = cat_labels(d["name"])
    fig = go.Figure(go.Bar(
        x=d[metric_key], y=labels, orientation="h", marker_color=colors,
        text=[fmt_value(v, m.fmt) for v in d[metric_key]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{text}<extra></extra>"))
    hi = d[metric_key].max()
    fig.update_layout(yaxis=dict(autorange="reversed"),
                      xaxis=dict(showticklabels=False, showgrid=False, range=[0, hi * 1.22 if hi > 0 else 1]))
    return _layout(fig, height=max(260, row * len(d) + 60),
                   title=dict(text=title or f"{m.label}, most to least severe", font=dict(size=14)))


def tier_stack_by_area(tiers_long, names, title="Need tiers by PUMA"):
    t = tiers_long.pivot_table(index="id", columns="tier", values="households", aggfunc="sum").reindex(columns=TIERS)
    t = t.div(t.sum(axis=1), axis=0)
    t = t.sort_values(["Crisis ($0 income)", "Extremely short"], ascending=False)
    fig = go.Figure()
    labels, row = cat_labels([names.get(i, i) for i in t.index])
    for tier, color in zip(TIERS[::-1], TIER_COLORS[::-1]):
        fig.add_bar(y=labels, x=t[tier], name=tier, orientation="h",
                    marker_color=color, hovertemplate=f"{tier}: %{{x:.1%}}<extra></extra>")
    fig.update_layout(barmode="stack", xaxis=dict(tickformat=".0%"), yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=-0.08, yanchor="top"))
    return _layout(fig, height=row * len(t) + 170, title=dict(text=title, font=dict(size=14)))


def budget_mix_by_area(df, title="Budget mix by PUMA (share of pre-tax budget)"):
    d = df.sort_values("pct_short", ascending=False)
    fig = go.Figure()
    colors = ["#b30000", "#e34a33", "#fc8d59", "#fdbb84", "#fdd49e", "#d9d9d9", "#969696"]
    labels, row = cat_labels(d["name"])
    for (stem, label), c in zip(COMPONENTS, colors):
        fig.add_bar(y=labels, x=d[f"share_{stem}"], name=label, orientation="h", marker_color=c,
                    hovertemplate=f"{label}: %{{x:.1%}}<extra></extra>")
    fig.update_layout(barmode="stack", xaxis=dict(tickformat=".0%"), yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=-0.08, yanchor="top"))
    return _layout(fig, height=row * len(d) + 170, title=dict(text=title + ", sorted by share below budget",
                                                             font=dict(size=14)))


def hh_type_bar(h, title="Who is missed: hidden need by household type"):
    d = h[h["hidden_need"] > 0].sort_values("hidden_need", ascending=True)
    fig = go.Figure(go.Bar(x=d["hidden_need"], y=d["hh_type"], orientation="h", marker_color="#e34a33",
                           text=[f"{v:,.0f}" for v in d["hidden_need"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} households<extra></extra>"))
    return _layout(fig, height=300, title=dict(text=title, font=dict(size=14)),
                   xaxis=dict(title="Households", range=[0, d["hidden_need"].max() * 1.25]))


def scatter(df, x, y, title, size="households", color=None, hover="name", diagonal=False):
    fig = px.scatter(df, x=x, y=y, size=size, color=color, hover_name=hover, size_max=14, opacity=0.6,
                     color_continuous_scale=PALETTE,
                     labels={c: METRIC[c].label if c in METRIC else EXTRA_LABELS.get(c, c) for c in (x, y, color) if c})
    if diagonal:
        lo = min(df[x].min(), df[y].min())
        hi = max(df[x].max(), df[y].max())
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="#888"))
    for axis, col in (("xaxis", x), ("yaxis", y)):
        if (col in METRIC and METRIC[col].fmt == "pct") or col in ("below_225fpl", "pct_short_shrunk"):
            fig.update_layout(**{axis: dict(tickformat=".0%")})
    return _layout(fig, height=420, title=dict(text=title, font=dict(size=14)))


def aid_compare(a, title):
    d = a.sort_values("moved_per_musd", ascending=True)
    fig = go.Figure(go.Bar(x=d["moved_per_musd"], y=d["component"], orientation="h", marker_color="#fc8d59",
                           text=[f"{v:.1f}" for v in d["moved_per_musd"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f} households moved up per $1M<extra></extra>"))
    return _layout(fig, height=300, title=dict(text=title, font=dict(size=14)),
                   xaxis=dict(title="Households moved up a tier per $1M",
                              range=[0, d["moved_per_musd"].max() * 1.22]))


def segment_hist(hist, marks, lo, hi):
    """Small income histogram (as % of each household's budget). Bars inside the chosen range are
    blue, the rest light gray. The y-axis is capped at the tallest regular bar so the catch-all
    200%+ bar doesn't flatten the rest; its true count is printed on it."""
    top = hist["lo"].max()
    inside = (hist["lo"] >= lo - 1e-9) & ((hist["lo"] < hi - 1e-9) | (hi >= top + 0.05 - 1e-9))
    x = (hist["lo"] + 0.025) * 100
    regular = hist["all"].iloc[:-1]
    cap = float(regular.max()) * 1.12 if regular.max() > 0 else float(hist["all"].max())
    y = hist["all"].clip(upper=cap)

    fig = go.Figure(go.Bar(
        x=x, y=y, width=3.3, marker=dict(color=["#1f6fb2" if i else "#d0d7de" for i in inside], line_width=0),
        customdata=[[f"{a*100:.0f}%" + ("+" if a >= top else f" to {b*100:.0f}%"), n]
                    for a, b, n in zip(hist["lo"], hist["hi"], hist["all"])],
        hovertemplate="%{customdata[0]} of budget<br>%{customdata[1]:,} households<extra></extra>"))
    last = hist["all"].iloc[-1]
    if last > cap:  # label the clipped 200%+ bar with its real size
        fig.add_annotation(x=x.iloc[-1], y=cap, text=f"{last/1000:,.0f}k", showarrow=False,
                           yshift=8, xanchor="right", xshift=4, font=dict(size=10, color="#555"))

    # reference lines, labelled above the plot; close labels are staggered so they never overlap
    names = {"Poverty line (typical household)": "Poverty", "Extremely short": "Extreme",
             "Budget line": "Budget", "Near miss": "Near miss"}
    prev, level = None, 0
    for name, v in sorted(marks.items(), key=lambda kv: kv[1]):
        level = (1 - level) if (prev is not None and (v - prev) * 100 < 18) else 0
        prev = v
        fig.add_vline(x=v * 100, line=dict(color="#8a8f98", width=1, dash="dot"))
        fig.add_annotation(x=v * 100, y=1, yref="paper", yanchor="bottom", yshift=2 + 13 * level,
                           text=f"{names.get(name, name)} {v*100:.0f}%", showarrow=False,
                           font=dict(size=10, color="#555"), xanchor="center")

    fig.update_layout(
        height=150, margin=dict(l=10, r=14, t=32, b=0), bargap=0.25, barcornerradius="45%",
        showlegend=False, font=FONT, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(visible=False, range=[0, cap * 1.08]),
        xaxis=dict(range=[0, (top + 0.05) * 100], tickmode="array",
                   tickvals=[0, 50, 100, 150, (top + 0.025) * 100],
                   ticktext=["0%", "50%", "100%", "150%", "200%+"], tickfont=dict(size=10, color="#666"),
                   showgrid=False, zeroline=False))
    return fig


def budget_donut(shares, title="Where a living budget goes"):
    """shares: {label: share}. Percent inside each slice, names in a legend (nothing can be cut off)."""
    items = sorted(shares.items(), key=lambda kv: -kv[1])
    colors = ["#b30000", "#e34a33", "#fc8d59", "#fdbb84", "#fdd49e", "#d9d9d9", "#bdbdbd"]
    fig = go.Figure(go.Pie(labels=[k for k, _ in items], values=[v for _, v in items], hole=0.58, sort=False,
                           marker=dict(colors=colors[:len(items)], line=dict(color="#fff", width=2)),
                           texttemplate="%{percent:.0%}", textposition="inside", insidetextorientation="horizontal",
                           direction="clockwise", hovertemplate="%{label}: %{percent}<extra></extra>"))
    fig.update_layout(uniformtext=dict(minsize=11, mode="hide"),
                      legend=dict(orientation="v", x=1.02, y=0.5, yanchor="middle", font=dict(size=12)),
                      annotations=[dict(text=f"<b>{items[0][1]:.0%}</b><br>{items[0][0].lower()}",
                                        showarrow=False, font=dict(size=16))])
    return _layout(fig, height=320, title=dict(text=title, font=dict(size=14)))


def puma_spread(df_spread, title="Share of households short, by area: blue dot = lowest neighborhood, "
                                  "red dot = highest, black line = area average"):
    """df_spread: name, avg, min, max (shares). Dumbbell: tract range with the PUMA average marked."""
    d = df_spread.sort_values("avg").copy()
    d["name"], row = cat_labels(d["name"])
    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_trace(go.Scatter(x=[r["min"], r["max"]], y=[r["name"]] * 2, mode="lines",
                                 line=dict(color="#c6dbef", width=6), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d["min"], y=d["name"], mode="markers", name="Lowest tract",
                             marker=dict(color="#6baed6", size=8),
                             hovertemplate="%{y}<br>Lowest tract: %{x:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["max"], y=d["name"], mode="markers", name="Highest tract",
                             marker=dict(color="#b30000", size=8),
                             hovertemplate="%{y}<br>Highest tract: %{x:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["avg"], y=d["name"], mode="markers", name="PUMA average",
                             marker=dict(color="#1f2328", size=11, symbol="line-ns-open", line_width=3),
                             hovertemplate="%{y}<br>PUMA average: %{x:.0%}<extra></extra>"))
    fig.update_layout(xaxis=dict(tickformat=".0%"), showlegend=False)
    return _layout(fig, height=row * len(d) + 150, title=dict(text=title, font=dict(size=14)))


def hpi_scatter(t, groups, healthy_cut, need_cut, colors):
    """Each tract: HPI percentile (x) vs share below budget (y), colored by agreement group."""
    fig = go.Figure()
    for g, c in colors.items():
        d = t[groups == g]
        fig.add_trace(go.Scatter(
            x=d["hpi_pctile"], y=d["pct_short"], mode="markers", name=f"{g} ({len(d)})",
            marker=dict(color=c, size=7 if g == "Hidden need" else 6, opacity=0.85 if g == "Hidden need" else 0.55,
                        line=dict(width=0.6 if g == "Hidden need" else 0, color="#fff")),
            customdata=d[["name"]].assign(puma=d["puma_name"]).values,
            hovertemplate="%{customdata[0]} · %{customdata[1]}<br>HPI percentile %{x:.0f}"
                          "<br>Below budget %{y:.0%}<extra></extra>"))
    fig.add_vline(x=healthy_cut, line=dict(color="#555", dash="dot", width=1))
    fig.add_hline(y=need_cut, line=dict(color="#555", dash="dot", width=1))
    fig.add_annotation(x=99, y=t["pct_short"].max(), xanchor="right", yanchor="top", showarrow=False,
                       text="<b>Hidden need</b><br>HPI says healthy, need is high", font=dict(size=11, color="#b30000"), bgcolor="rgba(255,255,255,.8)",
                       align="right")
    fig.add_annotation(x=1, y=t["pct_short"].max(), xanchor="left", yanchor="top", showarrow=False,
                       text="<b>Known need</b><br>both agree", font=dict(size=11, color="#c4572a"), align="left",
                       bgcolor="rgba(255,255,255,.8)")
    fig.update_layout(xaxis=dict(title="HPI percentile (higher = healthier)", range=[0, 100]),
                      yaxis=dict(title="Households below budget", tickformat=".0%"),
                      legend=dict(orientation="h", y=-0.22, x=0))
    return _layout(fig, height=480, title=dict(text="Every neighborhood: HPI score vs. share of households short",
                                               font=dict(size=14)))


def quartile_bar(q):
    """Share of all below-budget households living in each HPI quarter."""
    fig = go.Figure(go.Bar(
        x=[wrap(i, 10) for i in q.index], y=q["share_of_short"], marker_color=["#b30000", "#e34a33", "#fc8d59", "#fdbb84"],
        text=[f"{v:.0%}" for v in q["share_of_short"]], textposition="outside", cliponaxis=False,
        customdata=q[["short", "pct_short"]].values,
        hovertemplate="%{x}<br>%{customdata[0]:,.0f} households below budget (%{y:.0%} of all)"
                      "<br>%{customdata[1]:.0%} of households here are short<extra></extra>"))
    fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, q["share_of_short"].max() * 1.25],
                                 title="Share of short households"),
                      xaxis=dict(title="HPI percentile group"))
    return _layout(fig, height=340, title=dict(text="Where below-budget households live, by HPI score",
                                               font=dict(size=14)))
