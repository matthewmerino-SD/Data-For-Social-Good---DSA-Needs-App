"""Home page story: five questions, each answered by one big number and one simple chart.
Style follows the class deck: one red highlight against gray, direct labels, light axes.
Pure pandas + plotly, so every number can be checked outside Streamlit."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

RED, GRAY, BLUE, INK, MUTED = "#c4505c", "#bcc3cc", "#4f6f96", "#1f2a44", "#6b7280"
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"

CSS = f"""<style>
.st-key-story_q1, .st-key-story_q2, .st-key-story_q3, .st-key-story_q4, .st-key-story_q5, .st-key-story_q6 {{
  background:#f1f3f6; border-radius:18px; padding:26px 26px 22px; margin:6px 0 18px;}}
.sq-ask {{font-size:clamp(1.6rem,2.3vw,2.2rem); font-weight:800; color:{INK}; line-height:1.15; margin:6px 0 18px;}}
.sq-num {{font-size:clamp(3.4rem,5.5vw,5.2rem); font-weight:800; color:{RED}; line-height:1; letter-spacing:-.02em;
  margin-bottom:14px; white-space:nowrap;}}
.sq-txt {{font-size:1.12rem; line-height:1.45; color:#2b2f36;}}
.sq-note {{font-size:.9rem; line-height:1.45; color:{MUTED}; margin-top:14px;}}
.st-key-story_c1, .st-key-story_c2, .st-key-story_c3, .st-key-story_c4, .st-key-story_c5, .st-key-story_c6 {{
  background:#fff; border-radius:14px; box-shadow:0 4px 16px rgba(31,42,68,.08); padding:16px 18px 10px;
  gap:0.4rem;}}
.sc-title {{font-size:1.02rem; font-weight:700; color:#1f2328; line-height:1.3;}}
.sc-sub {{font-size:.85rem; color:{MUTED}; line-height:1.35; margin-top:2px;}}
.sc-legend {{display:flex; flex-wrap:wrap; gap:4px 18px; font-size:.85rem; color:#3d4651; line-height:1.35;}}
.sc-legend i {{display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:6px; vertical-align:-1px;}}
.sc-legend i.dot {{border-radius:50%;}}
</style>"""


def text(ask, num, sentence, note=""):
    n = f'<div class="sq-note">{note}</div>' if note else ""
    return f'<div class="sq-ask">{ask}</div><div class="sq-num">{num}</div><div class="sq-txt">{sentence}</div>{n}'


def money_k(v):
    return f"${v / 1e3:,.0f}K"


# ------------------------------------------------------------------ numbers
TYPE_ORDER = ["Families, kids under 6", "Families, older kids only", "Single parent", "3+ adults, no kids",
              "Two adults, no kids", "Single adult"]


def household_type(hh):
    adults = hh["no_adult"].astype(int)  # number of adults (19+) in the household
    kids = hh["n_kids"].astype(int) > 0
    return pd.Series(np.select(
        [kids & (adults <= 1), kids & (hh["has_under6"].astype(int) > 0), kids,
         adults >= 3, adults == 2],
        ["Single parent", "Families, kids under 6", "Families, older kids only",
         "3+ adults, no kids", "Two adults, no kids"], "Single adult"), index=hh.index)


def compute(hh, tract, county):
    """Everything the five charts need. hh: household frame from segment.load_households."""
    out = {"households": len(hh), "short": int(hh["short"].sum()), "pct_short": float(hh["short"].mean()),
           "median_budget": float(hh["hlb_year"].median()), "median_income": float(hh["hh_income"].median())}

    # Q1 income histogram, split into short / covered, $10K bins, last bin = $300K+
    cap, step = 300_000, 10_000
    inc = hh["hh_income"].clip(lower=0, upper=cap)
    b = (inc // step).astype(int).clip(upper=cap // step)
    h = pd.crosstab(b, hh["short"]).reindex(range(cap // step + 1), fill_value=0)
    h.columns = ["covered", "short"] if list(h.columns) == [0, 1] else h.columns
    h.index = h.index * step
    out["hist"], out["hist_cap"] = h, cap

    # Q2 hidden need by household type
    ha = hh[hh["no_adult"].astype(int) > 0]  # household types leave out the 235 households with no adult
    t = household_type(ha)
    g = ha.groupby(t).agg(households=("short", "size"), hidden=("hidden_need", "sum"))
    g["share"] = g["hidden"] / g["households"]
    out["types"] = g.reindex([x for x in TYPE_ORDER if x in g.index]).sort_values("share")

    # Q3 depth of the shortfall, among short households
    s = hh[hh["short"] == 1]
    gp = s["gap_year"] / s["hlb_year"]
    bands = pd.cut(gp, [0, 0.10, 0.25, 1.0001], labels=["Slightly short (under 10%)", "Moderately short (10% to 25%)",
                                                         "Severely short (over 25%)"], include_lowest=True)
    d = s.groupby(bands, observed=False).agg(households=("gap_year", "size"), gap=("gap_year", "median"))
    d["share"] = d["households"] / d["households"].sum()
    out["depth"] = d

    # Q4 housing vs transportation share of the budget, by tract
    T = tract[tract["reliable"]].copy()
    main = ["housing", "childcare", "transp", "healthcare"]
    excess = T[[f"share_{m}" for m in main]].sub([county[f"share_{m}"] for m in main], axis=1)
    T["pressure"] = excess.idxmax(axis=1).str.replace("share_", "")
    out["drivers"] = T[["name", "share_housing", "share_transp", "pressure", "pct_short", "households"]]
    out["county_housing"], out["county_transp"] = float(county["share_housing"]), float(county["share_transp"])
    out["driver_counts"] = T["pressure"].replace({"childcare": "other", "healthcare": "other"}).value_counts()
    out["driver_r"] = float(T["share_housing"].corr(T["share_transp"]))

    # Q5 what funders see (share below 225% FPL) vs hidden need, by tract
    x_med = T["below_225fpl"].median()
    y_top = T["pct_hidden"].quantile(0.75)
    T["flag"] = (T["below_225fpl"] < x_med) & (T["pct_hidden"] >= y_top)
    out["hidden"] = T[["name", "puma", "below_225fpl", "pct_hidden", "median_income", "flag", "households"]]
    out["hidden_xmed"], out["hidden_ytop"] = float(x_med), float(y_top)

    # Q6 spread inside each PUMA
    sp = T.groupby("puma")["pct_short"].agg(["min", "max", "count"])
    sp["range"] = sp["max"] - sp["min"]
    out["spread"] = sp.sort_values("range", ascending=False)
    out["tract_range"] = (float(T["pct_short"].min()), float(T["pct_short"].max()))
    return out


# ------------------------------------------------------------------ chart helpers
# Each chart_* returns (figure, title, subtitle, legend). Titles and legends are HTML around the chart, so long
# text wraps with the page instead of overlapping or being cut off inside the plot.
def legend(*items):
    """items: (color, label, shape) with shape 'sq' or 'dot'."""
    return '<div class="sc-legend">' + "".join(
        f'<span><i class="{shape}" style="background:{c}"></i>{label}</span>' for c, label, shape in items) + "</div>"


def _base(fig, height=360, l=10, r=16, t=12, b=10):
    fig.update_layout(
        height=height, margin=dict(l=l, r=r, t=t, b=b), paper_bgcolor="#fff", plot_bgcolor="#fff",
        font=dict(family=FONT, size=12, color=MUTED), showlegend=False,
        hoverlabel=dict(bgcolor="#fff", font=dict(family=FONT, color="#1f2328")))
    fig.update_xaxes(showgrid=False, linecolor="#d5dae1", ticks="outside", tickcolor="#d5dae1", zeroline=False,
                     automargin=True, title_font=dict(size=12))
    fig.update_yaxes(gridcolor="#eef0f3", linecolor="#d5dae1", zeroline=False, automargin=True,
                     title_font=dict(size=12))
    return fig


def chart_income(o):
    h, cap = o["hist"], o["hist_cap"]
    x = h.index + 5_000
    lab = [f"${i // 1000:,.0f}K to ${(i + 10_000) // 1000:,.0f}K" if i < cap else f"${cap // 1000:,.0f}K and up"
           for i in h.index]
    fig = go.Figure([
        go.Bar(x=x, y=h["short"], marker_color=RED, customdata=lab,
               hovertemplate="%{customdata}<br>%{y:,.0f} households can't cover their budget<extra></extra>"),
        go.Bar(x=x, y=h["covered"], marker_color=GRAY, customdata=lab,
               hovertemplate="%{customdata}<br>%{y:,.0f} households cover their budget<extra></extra>")])
    fig.update_layout(barmode="stack", bargap=0.08)
    mb = o["median_budget"]
    fig.add_vline(x=mb, line=dict(color="#3d4651", dash="dash", width=1))
    fig.add_annotation(x=mb, y=1, yref="paper", text=f"Typical budget {money_k(mb)}", showarrow=False,
                       xanchor="left", xshift=5, yanchor="top", font=dict(size=11, color="#3d4651"),
                       bgcolor="rgba(255,255,255,.85)")
    ticks = list(range(0, cap + 1, 100_000))
    fig.update_xaxes(tickvals=ticks, ticktext=[f"${v // 1000}K" if v < cap else f"${cap // 1000}K+" for v in ticks],
                     title="Annual household income", range=[-5_000, cap + 15_000])
    fig.update_yaxes(title="Households", tickformat="~s")
    return (_base(fig, 340),
            f"{o['pct_short']:.0%} of San Diego households can't cover their living budget",
            f"Households by income, $10K steps · median income {money_k(o['median_income'])}",
            legend((RED, "Can't cover their own budget", "sq"), (GRAY, "Covers it", "sq")))


def chart_types(o):
    g = o["types"]
    top = g["share"].idxmax()
    fig = go.Figure(go.Bar(
        x=g["share"], y=g.index, orientation="h", marker_color=[RED if i == top else GRAY for i in g.index],
        cliponaxis=False, text=[f"<b>{v:.0%}</b>" if i == top else f"{v:.0%}" for i, v in zip(g.index, g["share"])],
        textposition="outside", textfont=dict(color=[RED if i == top else MUTED for i in g.index], size=13),
        customdata=g["hidden"], hovertemplate="%{y}<br>%{x:.0%} in hidden need (%{customdata:,.0f} households)"
                                              "<extra></extra>"))
    fig.update_layout(bargap=0.32)
    fig.update_xaxes(range=[0, g["share"].max() * 1.25], showticklabels=False, ticks="", showline=False)
    fig.update_yaxes(showgrid=False, showline=False, ticks="", tickfont=dict(size=12, color="#3d4651"))
    _base(fig, 300, r=24).update_xaxes(ticks="", showline=False).update_yaxes(ticks="")
    return (fig,
            "Families with young children are the most likely to be missed",
            f"Share of each household type that can't cover its budget but earns above 225% of the poverty line "
            f"· {int(g.loc[top, 'hidden']):,} families with kids under 6",
            "")


def chart_depth(o):
    d = o["depth"]
    names = ["Slightly short<br>(under 10%)", "Moderately short<br>(10% to 25%)", "Severely short<br>(over 25%)"]
    fig = go.Figure(go.Bar(
        x=names, y=d["share"], marker_color=[GRAY, GRAY, RED], cliponaxis=False,
        text=[f"<b>{s:.0%}</b><br>gap {money_k(gp)}/yr" for s, gp in zip(d["share"], d["gap"])],
        textposition="outside", textfont=dict(color=[MUTED, MUTED, RED], size=12),
        customdata=d["households"],
        hovertemplate="%{x}<br>%{customdata:,.0f} households (%{y:.0%})<extra></extra>"))
    fig.update_layout(bargap=0.35)
    fig.update_yaxes(range=[0, d["share"].max() * 1.32], showticklabels=False, showgrid=False, showline=False)
    fig.update_xaxes(tickfont=dict(color="#3d4651", size=12), ticks="")
    sev = d["share"].iloc[-1]
    _base(fig, 320, t=8).update_xaxes(ticks="")
    return (fig,
            f"Most short households are far short: {sev:.0%} miss their budget by more than a quarter",
            f"Shortfall as a share of each household's budget · {int(d['households'].sum()):,} households that "
            f"can't cover basic needs · label shows the typical yearly gap",
            "")


def chart_drivers(o):
    t = o["drivers"]
    groups = [("other", "#d3d8de"), ("housing", BLUE), ("transp", RED)]
    fig = go.Figure()
    for key, color in groups:
        s = t[t["pressure"] == key] if key != "other" else t[t["pressure"].isin(["childcare", "healthcare"])]
        name = {"other": "childcare or healthcare", "housing": "housing", "transp": "transportation"}[key]
        fig.add_trace(go.Scatter(
            x=s["share_housing"], y=s["share_transp"], mode="markers",
            marker=dict(size=6, color=color, opacity=0.85, line=dict(width=0)),
            customdata=np.c_[s["name"], s["pct_short"]],
            hovertemplate="%{customdata[0]}<br>Housing %{x:.0%} · Transportation %{y:.0%} of budget"
                          f"<br>Runs furthest above average: {name}<br>%{{customdata[1]:.0%}} can't cover budget"
                          "<extra></extra>"))
    fig.add_vline(x=o["county_housing"], line=dict(color="#aab2bd", dash="dash", width=1))
    fig.add_hline(y=o["county_transp"], line=dict(color="#aab2bd", dash="dash", width=1))
    fig.update_xaxes(title="Housing's share of the budget", tickformat=".0%", nticks=6)
    fig.update_yaxes(title="Transportation's share", tickformat=".0%", nticks=6)
    c = o["driver_counts"]
    return (_base(fig, 380),
            "Where rent takes less of the budget, transportation takes more",
            f"Each dot is a census tract with 100+ households · dashed lines are county averages · "
            f"correlation r = {o['driver_r']:.2f}",
            legend((RED, f"Transportation runs highest ({c.get('transp', 0)} tracts)", "dot"),
                   (BLUE, f"Housing runs highest ({c.get('housing', 0)})", "dot"),
                   ("#d3d8de", f"Childcare or healthcare ({c.get('other', 0)})", "dot")))


def chart_hidden(o):
    t = o["hidden"]
    fig = go.Figure()
    for flag, color, size in [(False, "#d3d8de", 6), (True, RED, 7)]:
        s = t[t["flag"] == flag]
        fig.add_trace(go.Scatter(
            x=s["below_225fpl"], y=s["pct_hidden"], mode="markers",
            marker=dict(size=size, color=color, line=dict(width=0)),
            customdata=np.c_[s["name"], s["median_income"]],
            hovertemplate="%{customdata[0]}<br>Below 225% FPL: %{x:.0%}<br>Hidden need: %{y:.0%}"
                          "<br>Median income $%{customdata[1]:,.0f}<extra></extra>"))
    fig.add_vline(x=o["hidden_xmed"], line=dict(color="#aab2bd", dash="dash", width=1))
    fig.add_hline(y=o["hidden_ytop"], line=dict(color="#aab2bd", dash="dash", width=1))
    fig.update_xaxes(title="Below 225% of poverty line (what funders see)", tickformat=".0%", rangemode="tozero",
                     nticks=7)
    fig.update_yaxes(title="Hidden need", tickformat=".0%", range=[0, t["pct_hidden"].max() + 0.04], nticks=6)
    n = int(t["flag"].sum())
    return (_base(fig, 380),
            "Some of the highest hidden need sits in tracts that look well off",
            "Each dot is a census tract with 100+ households · dashed lines: county median poverty share and the "
            "top-25% cutoff for hidden need",
            legend((RED, f"{n} tracts better than average on poverty but in the top 25% for hidden need", "dot"),
                   ("#d3d8de", "All other tracts", "dot")))


def chart_spread(o, names, n=8):
    from .charts import wrap
    sp = o["spread"].head(n).iloc[::-1]
    labels = [wrap(names.get(i, i), 30) for i in sp.index]
    fig = go.Figure()
    for lo, hi, y in zip(sp["min"], sp["max"], labels):
        fig.add_trace(go.Scatter(x=[lo, hi], y=[y, y], mode="lines", line=dict(color=GRAY, width=6),
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=sp["min"], y=labels, mode="markers+text", marker=dict(size=11, color="#8a96a3"),
                             text=[f"{v:.0%}" for v in sp["min"]], textposition="middle left",
                             textfont=dict(color=MUTED), cliponaxis=False,
                             hovertemplate="%{y}<br>Lowest tract %{x:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=sp["max"], y=labels, mode="markers+text", marker=dict(size=11, color=RED),
                             text=[f"{v:.0%}" for v in sp["max"]], textposition="middle right",
                             textfont=dict(color=RED), cliponaxis=False,
                             hovertemplate="%{y}<br>Highest tract %{x:.0%}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", range=[-0.12, 1.1], tickvals=[0, 0.5, 1], showgrid=True, gridcolor="#eef0f3")
    lines = max(l.count("<br>") + 1 for l in labels)
    fig.update_yaxes(showgrid=False, showline=False, ticks="", tickfont=dict(size=11, color="#3d4651"))
    return (_base(fig, 30 + len(labels) * (16 * lines + 14)),
            "Inside one area, neighborhoods can be worlds apart",
            f"Lowest and highest tract in the {n} areas (PUMAs) with the widest spread · share of households that "
            f"can't cover their budget",
            legend(("#8a96a3", "Lowest tract", "dot"), (RED, "Highest tract", "dot")))


# ------------------------------------------------------------------ key takeaways (Insights tab)
# From the team's logistic regression fact-check (MSBA 507): predicts "missed" from household makeup and region only.
# Odds ratios per additional household member; held-out AUC 0.60.
# Age bands follow the data dictionary: preschooler 4-5, schooler 6-11, toddler 1-3, teenager 12-18.
MODEL_ODDS = {"Each child 4 to 5": 1.35, "Each child 6 to 11": 1.34, "Each extra adult": 1.25,
              "Each toddler (1 to 3)": 1.17, "Each infant": 1.13, "Each teenager (12 to 18)": 1.04}
MODEL_AUC = 0.60

ACCENT = "#c2410c"  # Insights: dark orange, alternating with ACCENT_LIGHT; red big numbers stay on the Home page
ACCENT_LIGHT = "#f08c00"
TAKEAWAY_CSS = f"""<style>
.kt-grid {{display:flex; flex-direction:column; background:#fff; border:1px solid #e3e8ef; border-radius:12px;
  margin:2px 0 18px; overflow:hidden;}}
.kt {{display:grid; grid-template-columns:150px minmax(0,1fr); column-gap:18px; align-items:center;
  padding:7px 16px; border-left:4px solid {ACCENT};}}
.kt + .kt {{border-top:1px solid #eef0f3;}}
.kt .n {{grid-row:1 / span 2; font-size:1.45rem; font-weight:800; color:{ACCENT}; line-height:1.15;
  overflow-wrap:anywhere;}}
.kt .h {{font-size:.95rem; font-weight:700; color:#1f2328; line-height:1.3;}}
.kt .t {{font-size:.86rem; color:#4a535e; line-height:1.4;}}
.kt .s {{color:{MUTED}; font-size:.78rem;}}
.kt:nth-child(even) {{border-left-color:{ACCENT_LIGHT};}}
.kt:nth-child(even) .n {{color:{ACCENT_LIGHT};}}
@media (max-width: 700px) {{ .kt {{grid-template-columns:1fr;}} .kt .n {{grid-row:auto;}} }}
</style>"""


def takeaways(o, hh):
    """List of (big number, headline, explanation, source) for the Insights key takeaways."""
    missed = float(hh["hidden_need"].mean())
    rob = load_robustness()
    kid_or = rob["baseline"] if rob else MODEL_ODDS["Each child 4 to 5"]
    odds = missed / (1 - missed) * kid_or
    with_child = odds / (1 + odds)
    ty, dp, dc = o["types"], o["depth"], o["driver_counts"]
    top = ty["share"].idxmax()
    return [
        (f"{missed:.1%}", "of households are missed by poverty-based help",
         "They can't cover their basic living budget, yet earn above 225% of the poverty line, the cutoff many "
         "programs use.", "Direct calculation, all households"),
        (f"+{kid_or - 1:.0%}", "higher odds of being missed for each child aged 4 to 11",
         f"The biggest effect of any household member. For a typical household, one more child aged 4 to 11 moves "
         f"the chance of being missed from about {missed:.0%} to about {with_child:.0%}, holding region and the rest "
         f"of the household the same. It holds up across income levels and regions (see Robustness check).",
         f"Logistic regression on household makeup and region (odds ratio {kid_or:.2f})"),
        (f"{ty.loc[top, 'share']:.0%}", f"of {top.lower().replace('families, ', 'families with ')} are missed",
         "The highest rate of any household type. Childcare costs push these families short even on incomes that "
         "look comfortable.", "Direct calculation by household type"),
        (f"{dp['share'].iloc[-1]:.0%}", "of short households miss their budget by more than a quarter",
         f"A typical gap of {money_k(dp['gap'].iloc[-1])} a year. Deep gaps need housing, childcare or job help, "
         f"not just small cash aid.", "Direct calculation, households below budget"),
        (f"{int(o['hidden']['flag'].sum())}", "neighborhoods look fine on poverty but rank top 25% for hidden need",
         "Funders using poverty rates would pass over them. See them on the Map Explorer.",
         "Census tracts with 100+ households"),
        (f"{MODEL_AUC:.2f}", "score (AUC) at finding individual missed households without income data",
         "A model that only knew family makeup and location was barely better than a coin flip (0.5). Finding "
         "hidden need takes income compared to real local costs.", "Logistic regression, held-out 25% test set (AUC)"),
    ]


def takeaways_html(items):
    cards = "".join(f'<div class="kt"><div class="n">{n}</div><div class="h">{h}</div><div class="t">{t} '
                    f'<span class="s">· Source: {s}</span></div></div>' for n, h, t, s in items)
    return TAKEAWAY_CSS + f'<div class="kt-grid">{cards}</div>'


# ------------------------------------------------------------------ robustness check (Insights tab)
def load_robustness():
    import json
    from .config import PROCESSED
    p = PROCESSED / "robustness.json"
    return json.loads(p.read_text()) if p.exists() else None


def chart_robust_checks(r):
    """One row per check: the odds ratio for one more child aged 4 to 11, with the bootstrap band on top."""
    rows = [("Main model (all households)", r["baseline"], "Main")]
    rows += [(s["label"], s["odds_ratio"], "Different model setups") for s in r["specs"][1:]]
    rows += [("Income " + b["label"].replace(" of poverty line", "") + " of poverty line", b["odds_ratio"],
              "Income level") for b in r["income_bands"] if b["odds_ratio"]]
    rows += [("Households with " + a["label"], a["odds_ratio"], "Number of adults") for a in r["adults"]
             if a["odds_ratio"]]
    labels = [l for l, _, _ in rows][::-1]
    vals = [v for _, v, _ in rows][::-1]
    groups = [g for _, _, g in rows][::-1]
    colors = [ACCENT if g == "Main" else (BLUE if v > 1 else GRAY) for v, g in zip(vals, groups)]
    fig = go.Figure()
    b = r["bootstrap"]
    fig.add_vrect(x0=b["low"], x1=b["high"], fillcolor="rgba(194,65,12,.10)", line_width=0)
    fig.add_vline(x=1, line=dict(color="#3d4651", width=1))
    for y, v in zip(labels, vals):
        fig.add_trace(go.Scatter(x=[1, v], y=[y, y], mode="lines", line=dict(color="#d5dae1", width=3),
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=vals, y=labels, mode="markers+text", marker=dict(size=12, color=colors),
        text=[f"×{v:.2f}" for v in vals], textposition="middle right", cliponaxis=False,
        textfont=dict(size=12, color="#3d4651"), customdata=groups,
        hovertemplate="%{y} (%{customdata})<br>Odds ×%{x:.2f} per child aged 4 to 11<extra></extra>"))
    hi = max(vals + [b["high"]])
    lo = min(vals + [b["low"], 1])
    fig.update_xaxes(range=[min(0.9, lo - 0.05), hi + 0.22], title="Odds ratio (1.0 = no effect)", showgrid=True,
                     gridcolor="#eef0f3")
    fig.update_yaxes(showgrid=False, showline=False, ticks="", tickfont=dict(size=12, color="#3d4651"))
    return _base(fig, 60 + 34 * len(rows), r=30)


def chart_robust_regions(r):
    reg = sorted([x for x in r["regions"] if x["odds_ratio"]], key=lambda x: x["odds_ratio"])
    from .charts import wrap
    labels = [wrap(x["name"], 34) for x in reg]
    vals = [x["odds_ratio"] for x in reg]
    fig = go.Figure(go.Bar(
        x=[v - 1 for v in vals], base=1, y=labels, orientation="h",
        marker_color=[BLUE if v > 1 else GRAY for v in vals], text=[f"×{v:.2f}" for v in vals],
        textposition="outside", cliponaxis=False, textfont=dict(size=11, color="#3d4651"),
        hovertemplate="%{y}<br>Odds ×%{text} per child aged 4 to 11<extra></extra>"))
    fig.add_vline(x=1, line=dict(color="#3d4651", width=1))
    fig.update_xaxes(range=[min(0.9, min(vals) - 0.05), max(vals) + 0.15], title="Odds ratio (1.0 = no effect)",
                     showgrid=True, gridcolor="#eef0f3")
    lines = max(l.count("<br>") + 1 for l in labels)
    fig.update_yaxes(showgrid=False, showline=False, ticks="", tickfont=dict(size=11, color="#3d4651"))
    fig.update_layout(bargap=0.3)
    return _base(fig, 50 + len(labels) * (16 * lines + 10), r=30)


def chart_robust_ml(r):
    m = r["ml"]
    rows = m["by_kids"]
    labels = [x["label"] for x in rows] + ["All households"]
    before = [x["from"] for x in rows] + [m["p_before"]]
    after = [x["to"] for x in rows] + [m["p_after"]]
    fig = go.Figure()
    for y, a, b in zip(labels, before, after):
        fig.add_trace(go.Scatter(x=[a, b], y=[y, y], mode="lines", line=dict(color=GRAY, width=6), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=before, y=labels, mode="markers+text", marker=dict(size=12, color="#8a96a3"),
                             text=[f"{v:.0%}" for v in before], textposition="middle left", cliponaxis=False,
                             textfont=dict(color=MUTED), hovertemplate="%{y}<br>Now: %{x:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=after, y=labels, mode="markers+text", marker=dict(size=12, color=ACCENT),
                             text=[f"{v:.0%}" for v in after], textposition="middle right", cliponaxis=False,
                             textfont=dict(color=ACCENT),
                             hovertemplate="%{y}<br>With one more child: %{x:.1%}<extra></extra>"))
    lo, hi = min(before + after), max(before + after)
    fig.update_xaxes(range=[max(0, lo - 0.07), hi + 0.07], tickformat=".0%", title="Chance of being missed",
                     showgrid=True, gridcolor="#eef0f3")
    fig.update_yaxes(showgrid=False, showline=False, ticks="", tickfont=dict(size=12, color="#3d4651"),
                     autorange="reversed")
    return _base(fig, 60 + 46 * len(labels), r=30)



# ------------------------------------------------------------------ neighborhood types (k-means, Insights tab)
def load_clusters():
    import json
    from .config import PROCESSED
    p, c = PROCESSED / "clusters.json", PROCESSED / "tract_clusters.csv"
    if not p.exists() or not c.exists():
        return None, None
    return json.loads(p.read_text()), pd.read_csv(c, dtype={"id": str}).set_index("id")["type"]


def chart_types_scatter(tract, types, cl):
    """Share below budget vs hidden need, one dot per tract, colored by neighborhood type."""
    t = tract.join(cl.rename("type"), how="inner")
    fig = go.Figure()
    for ty in types:
        s = t[t["type"] == ty["key"]]
        fig.add_trace(go.Scatter(
            x=s["pct_short"], y=s["pct_hidden"], mode="markers", name=ty["name"],
            marker=dict(size=6, color=ty["color"], opacity=0.8, line=dict(width=0)),
            customdata=np.c_[s["name"], s["median_income"]],
            hovertemplate=f"<b>{ty['name']}</b><br>%{{customdata[0]}}<br>Below budget %{{x:.0%}} · hidden need "
                          "%{y:.0%}<br>Median income $%{customdata[1]:,.0f}<extra></extra>"))
    fig.update_xaxes(title="Households below budget", tickformat=".0%", showgrid=True, gridcolor="#eef0f3")
    fig.update_yaxes(title="Hidden need", tickformat=".0%")
    return _base(fig, 380)


def types_table_html(c):
    """Profiles side by side; cells shaded by how far each type sits from the county average."""
    feats = c["features"]
    order = ["pct_short", "pct_hidden", "pct_extreme", "median_income", "cost_index", "share_housing",
             "share_childcare", "share_transp", "pct_with_kids_under6", "pct_housing_burden50"]

    def fmt(f, v):
        return f"${v / 1e3:,.0f}K" if f == "median_income" else (f"{v:.0f}" if f == "cost_index" else f"{v:.0%}")

    head = "".join(f'<th><span class="dot" style="background:{t["color"]}"></span>{t["name"]}</th>' for t in c["types"])
    rows = ""
    for f in order:
        cv = c["county"][f]
        vals = [t["profile"][f] for t in c["types"]]
        spread = max(abs(v - cv) for v in vals) or 1
        cells = ""
        for v in vals:
            a = min(abs(v - cv) / spread, 1) * 0.35
            bg = f"rgba(196,80,92,{a:.2f})" if v > cv else f"rgba(79,111,150,{a:.2f})"
            cells += f'<td style="background:{bg}">{fmt(f, v)}</td>'
        rows += f"<tr><th class='r'>{feats[f]}</th>{cells}<td class='cty'>{fmt(f, cv)}</td></tr>"
    return f"""<style>
.nt-wrap {{overflow-x:visible;}}
.nt {{width:100%; border-collapse:collapse; font-size:.85rem; table-layout:fixed;}}
.nt th, .nt td {{padding:7px 8px; border-bottom:1px solid #eef0f3; text-align:center; vertical-align:middle;
  line-height:1.25; overflow-wrap:anywhere;}}
.nt thead th {{font-size:.78rem; color:#1f2328; font-weight:700; border-bottom:2px solid #e3e8ef;}}
.nt th.r {{text-align:left; color:#3d4651; font-weight:600; width:22%;}}
.nt td.cty {{color:{MUTED}; font-style:italic;}}
.nt .dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:-1px;}}
</style><div class="nt-wrap"><table class="nt"><thead><tr><th class="r"></th>{head}<th>County average</th></tr>
</thead><tbody>{rows}</tbody></table></div>"""


def type_cards_html(c):
    cards = ""
    for t in c["types"]:
        p = t["profile"]
        cards += f"""<div class="ntc" style="border-top:5px solid {t['color']}">
<div class="ntc-h">{t['name']}</div>
<div class="ntc-n">{t['tracts']} neighborhoods · {t['households']:,} households</div>
<div class="ntc-stats"><div><b>{p['pct_short']:.0%}</b><span>below budget</span></div>
<div><b>{p['pct_hidden']:.0%}</b><span>hidden need</span></div>
<div><b>{t['short_households'] / 1e3:,.0f}K</b><span>households short</span></div></div>
<div class="ntc-t">{t['description']}</div>
<div class="ntc-help"><b>Help that fits:</b> {t['help']}</div>
<div class="ntc-where">Most common in: {', '.join(t['top_areas'])}</div></div>"""
    return f"""<style>
.ntc-grid {{display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; margin:6px 0 18px;}}
.ntc {{background:#fff; border:1px solid #e3e8ef; border-radius:12px; padding:14px 16px;}}
.ntc-h {{font-size:1.05rem; font-weight:800; color:#1f2328; line-height:1.25;}}
.ntc-n {{font-size:.82rem; color:{MUTED}; margin:3px 0 10px;}}
.ntc-stats {{display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:6px; margin-bottom:10px;}}
.ntc-stats div {{background:#f6f8fb; border-radius:8px; padding:6px 8px;}}
.ntc-stats b {{display:block; font-size:1.2rem; color:#1f2328;}}
.ntc-stats span {{font-size:.75rem; color:{MUTED}; line-height:1.2; display:block;}}
.ntc-t {{font-size:.9rem; color:#3d4651; line-height:1.45; margin-bottom:8px;}}
.ntc-help {{font-size:.88rem; color:#1f2328; line-height:1.45; background:#f1f7f3; border-radius:8px; padding:8px 10px;}}
.ntc-where {{font-size:.78rem; color:{MUTED}; margin-top:8px; line-height:1.35;}}
</style><div class="ntc-grid">{cards}</div>"""


# ------------------------------------------------------------------ "by the numbers" (Insights, presentation facts)
CA_MIN_WAGE = 16.00  # California statewide minimum wage, 2024


def wow_facts(hh):
    """Standout facts, all calculated from the household data. Returns (number, headline, detail)."""
    short = hh["short"].astype(bool)
    s = hh[short]
    pov_share = float((s["hh_income"] < s["fpl"]).mean())
    b225_share = float((s["hh_income"] < 2.25 * s["fpl"]).mean())
    kids_short, kids_all = float(s["n_kids"].sum()), float(hh["n_kids"].sum())
    fam = hh[(hh["no_adult"] == 2) & (hh["n_kids"] == 2)]
    fam_budget = float(fam["hlb_year"].median())
    fam_x_pov = float((fam["hlb_year"] / fam["fpl"]).median())
    hourly = fam_budget / (2 * 2080)
    by_tract = fam.groupby("geoid", observed=True)["hlb_year"].median()
    by_tract = by_tract[fam.groupby("geoid", observed=True).size() >= 30]
    rich_short = int((s["hh_income"] >= 100_000).sum())
    rich_short150 = int((s["hh_income"] >= 150_000).sum())
    gap_all = float(s["gap_year"].sum())
    gap_hidden = float(hh.loc[hh["hidden_need"].astype(bool), "gap_year"].sum())
    near = int(((hh["hh_income"] >= hh["hlb_year"]) & (hh["hh_income"] < 1.10 * hh["hlb_year"])).sum())
    return [
        ("1 in 5", "struggling households is below the poverty line",
         f"Of the {int(short.sum()):,} households that can't cover basics, only {pov_share:.0%} fall under the federal "
         f"poverty line. Even the 225% cutoff catches just {b225_share:.0%}."),
        (f"{kids_short / kids_all:.0%}", "of San Diego's kids and teens live in a household that can't cover basics",
         f"{kids_short / 1e3:,.0f}K of {kids_all / 1e3:,.0f}K children and teens (up to age 18)."),
        (f"${fam_budget / 1e3:,.0f}K", "a year for a family of four to cover basics",
         f"{fam_x_pov:.1f} times the poverty line. That's ${hourly:,.0f} an hour for both parents working full time, "
         f"{hourly / CA_MIN_WAGE:.1f} times California's ${CA_MIN_WAGE:.0f} minimum wage."),
        (f"{rich_short / 1e3:,.0f}K", "households earning over $100,000 still can't cover basics",
         f"Including {rich_short150:,} earning over $150,000."),
        (f"${gap_all / 1e9:,.0f}B", "a year to close every household's gap",
         f"The hidden-need group alone, missed by poverty cutoffs, is short ${gap_hidden / 1e9:,.1f}B a year."),
        (f"${(by_tract.max() - by_tract.min()) / 1e3:,.0f}K", "swing in what the same family needs, by neighborhood",
         f"A family of four needs anywhere from ${by_tract.min() / 1e3:,.0f}K to ${by_tract.max() / 1e3:,.0f}K a year "
         f"depending on where it lives."),
        (f"{near / 1e3:,.1f}K", "households are one shock away",
         "They cover their budget by less than 10%. A rent increase or a car repair would push them under."),
    ]


def wow_html(items):
    cards = "".join(f'<div class="kt kt-b"><div class="n">{n}</div><div class="h">{h}</div><div class="t">{t}</div>'
                    f'</div>' for n, h, t in items)
    return (TAKEAWAY_CSS +
            f'<div class="kt-grid">{cards}</div>')
