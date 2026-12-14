"""Hidden Need vs HPI: where the Healthy Places Index says a neighborhood is fine but families can't
afford the basics. Every number is computed from the data (src/hpi.py)."""

import pandas as pd
import streamlit as st

from src import charts, home, hpi
from src.config import fmt_value
from src.state import require_data

data = require_data()
ss = st.session_state
NOBAR = {"displayModeBar": False}

st.html(home.CSS)
st.html("""<style>
.hn-hero {background:linear-gradient(135deg,#3a0d0d 0%,#6e1414 55%,#9b1c1c 100%); color:#fff; border-radius:20px;
  padding:30px 34px 26px; box-shadow:0 10px 30px rgba(80,10,10,.25);}
.hn-hero .hp-eyebrow {color:#ffc9bd;}
.hn-hero h1 {font-size:clamp(1.8rem,2.8vw,2.6rem); line-height:1.1; margin:.35rem 0 .6rem; color:#fff; font-weight:800;}
.hn-hero p {color:#f5dcd6; font-size:1.05rem; line-height:1.5; margin:0 0 20px; max-width:62rem;}
.hn-hero .hp-stat {background:rgba(255,255,255,.09); border-color:rgba(255,255,255,.16);}
.hn-hero .hp-stat .l {color:#f5dcd6;}
.hn-maptitle {font-weight:800; font-size:1.05rem; color:#1f2328; margin-bottom:2px;}
.hn-mapsub {color:#5b6470; font-size:.9rem; margin-bottom:6px;}
.hn-map img {width:100%; height:auto;}
.hn-legend {display:flex; gap:6px; align-items:center; justify-content:center; font-size:.8rem; color:#5b6470; margin-top:4px;}
.hn-legend span.sw {display:inline-block; width:22px; height:10px; border-radius:3px;}
.hn-cmp {width:100%; border-collapse:separate; border-spacing:0; font-size:.98rem;}
.hn-cmp th {text-align:right; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em; color:#5b6470;
  padding:8px 12px; border-bottom:2px solid #e3e8ef;}
.hn-cmp th:first-child, .hn-cmp td:first-child {text-align:left;}
.hn-cmp td {padding:10px 12px; border-bottom:1px solid #eef1f5; text-align:right; color:#1f2328;}
.hn-cmp td.h {color:#b30000; font-weight:800;}
.hn-cmp tr.key td {background:#fff6f4;}
.hn-groups {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin-top:6px;}
.hn-g {border-radius:12px; padding:10px 12px; border:1px solid #e3e8ef; background:#f6f8fb;}
.hn-g b {display:block; font-size:1.5rem;} .hn-g span {font-size:.82rem; color:#5b6470;}
.hn-note {background:#f6f8fb; border-left:4px solid #1f6fb2; border-radius:6px; padding:12px 16px; color:#3d4651;
  font-size:.95rem; line-height:1.55;}
</style>""")

if not data.has_hpi:
    st.title("Hidden Need vs HPI")
    st.warning("HPI data isn't loaded. Save the HPI tract file as `data/external/hpi_tracts.csv` "
               "(see Data & Definitions), then run `python scripts/build_data.py`.", icon=":material/info:")
    st.stop()

T = hpi.frame(data.tract)
T["puma_name"] = [data.name("puma", p) for p in T["puma"]]

# ------------------------------------------------------------------ adjustable definitions (sidebar-free)
ss.setdefault("hn_healthy", hpi.HEALTHY_DEFAULT)
ss.setdefault("hn_need_top", int(round((1 - hpi.NEED_Q_DEFAULT) * 100)))
healthy_cut, need_top = ss.hn_healthy, ss.hn_need_top
groups = hpi.classify(T, healthy_cut, 1 - need_top / 100)
need_cut = T["pct_short"].quantile(1 - need_top / 100)
H = hpi.headline(T, healthy_cut)

# ------------------------------------------------------------------ banner
cards = [
    (f"{H['short_in_healthy_share']:.0%}", f"of below-budget households live where HPI says healthy "
                                           f"(percentile {healthy_cut}+)", "hp-white"),
    (f"{H['short_in_healthy_ppl'] / 1e3:,.0f}K", "people in those households", "hp-gold"),
    (f"{H['low_hpi_reach_short']:.0%}", f"reached by targeting the lowest-HPI quarter ({H['low_hpi_tracts']} tracts)",
     "hp-white"),
    (f"{H['r2_hidden']:.0%}", "of the differences in hidden need that HPI explains", "hp-gold"),
]
stat_html = "".join(f'<div class="hp-stat"><div class="n {c}">{n}</div><div class="l">{l}</div></div>'
                    for n, l, c in cards)
st.html(f"""<div class="hn-hero">
  <div class="hp-eyebrow">Hidden need · Healthy Places Index comparison</div>
  <h1>Most families who can't afford the basics live where the Healthy Places Index says things are fine.</h1>
  <p>The Healthy Places Index (HPI) scores neighborhoods on health-related conditions and is widely used to decide
  where help goes. It ranks places well, but it measures <b>places, not families</b>, and its income measure is
  built on the federal poverty line. The living budget shows who is short <b>in every neighborhood</b>.</p>
  <div class="hp-stats">{stat_html}</div>
</div>""")

# ------------------------------------------------------------------ two maps
st.html('<div class="hp-sec">Two views of the same county</div>'
        '<div class="hp-secsub">Darker = worse on each measure. Blue outlines mark the hidden-need neighborhoods: '
        'HPI rates them healthy, but they are in the top '
        f'{need_top}% for households below budget.</div>')
hidden_ids = set(groups[groups == "Hidden need"].index)


@st.cache_data(show_spinner=False)
def maps(hidden_key, _hidden):
    left = home.county_svg(data.tract_geo, data.tract["hpi_pctile"], worse="low", highlight=_hidden,
                           base_stroke="#ffffff")
    right = home.county_svg(data.tract_geo, data.tract["pct_short"], highlight=_hidden, base_stroke="#ffffff")
    return left, right


svg_l, svg_r = maps(tuple(sorted(hidden_ids)), hidden_ids)
legend = "".join(f'<span class="sw" style="background:{c}"></span>' for c in home.PALETTE)
m1, m2 = st.columns(2, gap="large")
with m1:
    st.html(f'<div class="hn-maptitle">What HPI sees</div><div class="hn-mapsub">HPI percentile (darker = less '
            f'healthy)</div><div class="hn-map">{home.svg_img(svg_l, "HPI map")}</div>'
            f'<div class="hn-legend">Healthier {legend} Less healthy</div>')
with m2:
    st.html(f'<div class="hn-maptitle">What the living budget sees</div><div class="hn-mapsub">Share of '
            f'households below budget (darker = more short)</div><div class="hn-map">'
            f'{home.svg_img(svg_r, "Living budget map")}</div>'
            f'<div class="hn-legend">Fewer short {legend} More short</div>')

# ------------------------------------------------------------------ where they disagree
st.html('<div class="hp-sec">Where the two measures disagree</div>'
        '<div class="hp-secsub">Each dot is a neighborhood. HPI and the living budget usually agree on which places '
        f'are worse off (correlation {H["corr_short"]:.2f}), but not on <b>how many families</b> are struggling.</div>')
c1, c2 = st.columns([1.6, 1], gap="large")
with c1:
    st.plotly_chart(charts.hpi_scatter(T, groups, healthy_cut, need_cut, hpi.GROUP_COLORS),
                    use_container_width=True, config=NOBAR)
with c2:
    counts = groups.value_counts()
    hh = T.groupby(groups)["households"].sum()
    st.html('<div class="hn-groups" style="grid-template-columns:repeat(2,minmax(0,1fr))">' + "".join(
        f'<div class="hn-g" style="border-left:5px solid {hpi.GROUP_COLORS[g]}"><b>{int(counts.get(g, 0))}</b>'
        f'<span><b style="font-size:.9rem;display:inline">{g}</b><br>{hpi.GROUP_HELP[g]}<br>'
        f'{int(hh.get(g, 0)):,} households</span></div>' for g in hpi.GROUPS) + "</div>")
    with st.expander("Adjust the definitions"):
        st.slider("HPI percentile that counts as \"looks healthy\"", 30, 80, step=5, key="hn_healthy",
                  help="HPI percentiles rank every California tract from 0 (least healthy) to 100.")
        st.slider("High need = top X% of neighborhoods by share below budget", 10, 50, step=5, key="hn_need_top")

# ------------------------------------------------------------------ where short households live
q = hpi.by_quartile(T)
c1, c2 = st.columns([1, 1.3], gap="large")
with c1:
    st.html(home.question(
        "", "Who HPI targeting would miss", f"{1 - H['low_hpi_reach_short']:.0%}",
        "of below-budget households live outside the lowest-HPI quarter of neighborhoods.",
        f"A common rule is to focus on neighborhoods in HPI's bottom quarter. In San Diego County that means "
        f"{H['low_hpi_tracts']} tracts, which hold only <b>{H['low_hpi_reach_short']:.0%}</b> of households short of "
        f"budget, {H['low_hpi_reach_extreme']:.0%} of those more than 50% short, and just "
        f"<b>{H['low_hpi_reach_hidden']:.0%}</b> of the hidden-need households. About "
        f"<b>{H['missed_by_low_hpi_hh'] / 1e3:,.0f}K households</b> short of budget would be left out."
    ).replace('<span class="hp-badge"></span>', ""))
with c2:
    st.plotly_chart(charts.quartile_bar(q), use_container_width=True, config=NOBAR)

# ------------------------------------------------------------------ why
W = hpi.why(T, groups)
rows = [("median_income", "usd"), ("below_225fpl", "pct"), ("cost_index", "idx"), ("share_housing", "pct"),
        ("pct_hidden", "pct"), ("pct_short", "pct"), ("hpi_pctile", "num")]
key_rows = {"below_225fpl", "cost_index", "share_housing"}
table = "".join(
    f'<tr class="{"key" if k in key_rows else ""}"><td>{W.at[k, "label"]}</td>'
    f'<td class="h">{fmt_value(W.at[k, "hidden"], f)}</td><td>{fmt_value(W.at[k, "known"], f)}</td>'
    f'<td>{fmt_value(W.at[k, "county"], f)}</td></tr>' for k, f in rows)
st.html('<div class="hp-sec">Why HPI misses them</div>'
        '<div class="hp-secsub">Average high-need neighborhood that HPI rates healthy, compared with one HPI '
        'already flags.</div>')
c1, c2 = st.columns([1.25, 1], gap="large")
with c1:
    st.html(f'<table class="hn-cmp"><tr><th></th><th>High need, HPI says healthy</th><th>High need, HPI agrees</th>'
            f'<th>County average</th></tr>{table}</table>')
with c2:
    st.html(f"""<div class="hn-note"><b>The pattern:</b> families in hidden-need neighborhoods earn more
    ({fmt_value(W.at['median_income', 'hidden'], 'usd')} vs {fmt_value(W.at['median_income', 'known'], 'usd')}),
    so fewer fall below the poverty-based cutoffs HPI relies on. But they live in more expensive places
    (cost index {W.at['cost_index', 'hidden']:.0f} vs {W.at['cost_index', 'known']:.0f}) where housing takes a bigger
    share of the budget. They are short because of <b>what it costs to live there</b>, which HPI doesn't measure.
    <br><br>Adding cost of living, young children and rent burden to HPI raises how much of the differences in need
    between neighborhoods can be explained from <b>{H['r2_short']:.0%}</b> to <b>{H['r2_plus']:.0%}</b>.</div>""")

# ------------------------------------------------------------------ neighborhoods to look at first
st.html('<div class="hp-sec">Neighborhoods to look at first</div>'
        '<div class="hp-secsub">Hidden-need neighborhoods, highest share of households short first. '
        'Click a row to open it on the map.</div>')
top = T[groups == "Hidden need"].sort_values("pct_short", ascending=False)
if len(top) < 10:  # fill with the next most-short neighborhoods HPI rates healthy
    more = T[(T["hpi_pctile"] >= healthy_cut) & ~T.index.isin(top.index)].sort_values("pct_short", ascending=False)
    top = pd.concat([top, more.head(10 - len(top))])
show = top[["name", "puma_name", "hpi_pctile", "pct_short", "pct_hidden", "median_income", "households"]].copy()
for c in ["pct_short", "pct_hidden"]:
    show[c] = show[c] * 100
event = st.dataframe(
    show, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row",
    key="hn_table", height=38 + 35 * len(show) + 2, column_config={
        "name": st.column_config.TextColumn("Neighborhood", width="small"),
        "puma_name": st.column_config.TextColumn("Area", width="medium"),
        "hpi_pctile": st.column_config.ProgressColumn("HPI pctile", min_value=0, max_value=100, format="%.0f",
                                                      width="small"),
        "pct_short": st.column_config.ProgressColumn("Below budget", min_value=0, max_value=100, format="%.0f%%",
                                                     width="small"),
        "pct_hidden": st.column_config.NumberColumn("Hidden need", format="%.0f%%", width="small"),
        "median_income": st.column_config.NumberColumn("Median income", format="$%.0f", width="small"),
        "households": st.column_config.NumberColumn("Households", format="%d", width="small")})
rows_sel = event.selection.rows if event and hasattr(event, "selection") else []
if rows_sel:
    tid = show.index[rows_sel[0]]
    ss.map_level, ss.sel_puma, ss.sel_tract = "tract", T.at[tid, "puma"], tid
    ss.map_nonce = ss.get("map_nonce", 0) + 1
    ss.map_group, ss.map_metric, ss.w_group = "Need", "pct_short", "Need"
    st.switch_page("views/map_explorer.py")

# ------------------------------------------------------------------ how to read HPI
st.html('<div class="hp-sec">How to read this page</div>')
st.html(f"""<div class="hn-note">
<b>Healthy Places Index (HPI) 3.0</b> combines 23 neighborhood conditions in 8 areas (economic, education,
healthcare access, housing, neighborhood, clean environment, social, transportation) into one score per census
tract, then ranks every California tract from 0 (least healthy) to 100 (healthiest). It mostly uses 2015 to 2019
data. Here it is matched to {H['tracts']} of San Diego County's tracts (2020 boundaries); tracts HPI doesn't score
and those under 100 households are left out.<br><br>
<b>What this comparison shows:</b> HPI is good at ranking places, and this app agrees on which places struggle
most. What HPI can't show is how many families in each place can't cover a living budget, because it averages
over the whole neighborhood and its income measure is tied to the poverty line. Use HPI to see conditions in a
place; use the living budget to see who is short there.<br><br>
<span style="font-size:.85rem">Source: Public Health Alliance of Southern California, California Healthy Places
Index (healthyplacesindex.org), downloaded via the HPI API. Used under the HPI terms of use.</span></div>""")
