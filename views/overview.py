"""Home: the story in plain language, big numbers, and the five key findings.
Every number is computed from the processed data, so it stays in sync with the rest of the app."""

import streamlit as st

from src import home, story
from src.config import puma_short_name
from src.metrics import FPL_BASE, FPL_PER_EXTRA, HIDDEN_FPL
from src.state import get_story, require_data

data = require_data()
s = data.summary
P, T = data.puma, data.tract[data.tract["reliable"]]
H = data.hh_types[data.hh_types["level"] == "county"].set_index("hh_type")
NOBAR = {"displayModeBar": False}


def big(n):
    """1459737 -> '1.46M', 758381 -> '758K'"""
    if n >= 1e9:
        return f"${n / 1e9:,.0f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:,.0f}K"
    return f"{n:,.0f}"


st.html(home.CSS)


@st.cache_data(show_spinner=False)
def county_map_svg(_data_key):
    return home.county_svg(data.tract_geo, data.tract["pct_short"])


def question(n, ask, big_num, answer_html, why, mini=None):
    st.html(home.question(n, ask, big_num, answer_html, why, mini))


# ------------------------------------------------------------------ hero
st.html(home.hero(
    [(f"{s['pct_short']:.0%}", "of households can't cover basic costs", "hp-hot"),
     (big(s["short_people"]), "people live in those households", "hp-white"),
     (big(s["hidden_people"]), "people the poverty line misses", "hp-cool"),
     (f"${s['total_gap_billion']:.0f}B", "a year to close the gap", "hp-gold")],
    county_map_svg(len(data.tract)),
    f"{T['pct_short'].min():.0%}", f"{T['pct_short'].max():.0%}"))

fam = H.loc["2+ adults with kids"]
fpl4 = FPL_BASE + 3 * FPL_PER_EXTRA
st.html(home.compare(fpl4, float(fam["median_budget"]), 90_000))

st.html(story.CSS)
st.html('<div class="hp-sec">What the data shows</div>'
        '<div class="hp-secsub">Six questions, each answered with one number and one chart. '
        'Hover over any chart for details.</div>')


o = get_story()
names = {k: puma_short_name(k) for k in P.index}


def block(n, ask, num, sentence, chart, note=""):
    fig, title, sub, leg = chart
    with st.container(key=f"story_q{n}"):
        c1, c2 = st.columns([1, 1.75], gap="large", vertical_alignment="center")
        with c1:
            st.html(story.text(ask, num, sentence, note))
        with c2:
            with st.container(key=f"story_c{n}"):
                st.html(f'<div class="sc-title">{title}</div><div class="sc-sub">{sub}</div>')
                st.plotly_chart(fig, use_container_width=True, config=NOBAR)
                if leg:
                    st.html(leg)


ty, dp, dc = o["types"], o["depth"], o["driver_counts"]
top_type = ty["share"].idxmax()
sev = dp.iloc[-1]
sp = o["spread"].iloc[0]

block(1, "How many fall short?", f"{o['pct_short']:.0%}",
      f"of San Diego households earn less than their basic living budget. A typical household needs "
      f"<b>{story.money_k(o['median_budget'])}</b> a year.",
      story.chart_income(o),
      f"That's {o['short']:,} households and {big(s['short_people'])} people.")
block(2, "Who is missed?", f"{ty.loc[top_type, 'share']:.0%}",
      f"of {top_type.lower().replace('families, ', 'families with ')} can't cover their budget yet earn above "
      f"{HIDDEN_FPL:.0%} of the poverty line, the highest of any household type.",
      story.chart_types(o),
      f"Across all types, {big(s['hidden_people'])} people are in this hidden need.")
block(3, "How deep is the need?", f"{sev['share']:.0%}",
      f"of the {int(dp['households'].sum()):,} short households miss their budget by more than a quarter, "
      f"a typical gap of <b>{story.money_k(sev['gap'])}</b> a year.",
      story.chart_depth(o),
      "Small gaps suit cash aid; deep gaps need housing, childcare or job help.")
block(4, "What drives the gap?", f"{dc.get('transp', 0)}",
      f"tracts face transportation, not rent, as their main extra pressure (vs. {dc.get('housing', 0)} for housing, "
      f"{dc.get('other', 0)} for childcare or healthcare).",
      story.chart_drivers(o),
      f"Housing is still the biggest single cost, about {s['budget_shares']['Housing']:.0%} of a typical budget.")
block(5, "Where is the hidden need?", f"{int(o['hidden']['flag'].sum())}",
      "tracts look better than average on the poverty measure funders use but rank in the top 25% for hidden need.",
      story.chart_hidden(o),
      "Find them in <b>Map Explorer</b>, or compare with the Healthy Places Index in <b>Hidden Need vs HPI</b>.")
block(6, "Does geography change the story?", f"{sp['max']:.0%}",
      f"of households are short in one neighborhood of <b>{names.get(o['spread'].index[0])}</b>, "
      f"while another in the same area is at {sp['min']:.0%}.",
      story.chart_spread(o, names),
      "Averages over big areas hide the pockets that need help most, which is why this tool works tract by tract.")

st.divider()
st.caption(f"Data: Data Science Alliance Household Living Budget synthetic population ({s['households']:,} modelled "
           f"households, 2024 dollars). Levels are a higher-end estimate; see **Models & Methods** and "
           f"**Data & Definitions** for how every number is made.")
