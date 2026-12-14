"""Aid Simulator: what if aid covered part of one budget cost for every short household?"""

import streamlit as st

from src import charts
from src.config import COMPONENTS, fmt_value
from src.state import require_data

data = require_data()
a = data.aid
NOBAR = {"displayModeBar": False}

st.title("Aid Simulator")
st.markdown("Pick a cost to help with and how much aid covers. Aid goes to every household that is "
            "below budget in the chosen area. Results show how many households move up a need tier.")

c1, c2, c3 = st.columns([1.3, 1.3, 2])
comp = c1.selectbox("Aid covers", [lab for _, lab in COMPONENTS])
cov = c2.select_slider("Share of that cost covered", [0.25, 0.5, 0.75, 1.0], value=1.0,
                       format_func=lambda v: f"{v:.0%}")
area_opts = ["06073"] + list(data.puma.sort_values("name").index)
area = c3.selectbox("Area", area_opts,
                    format_func=lambda i: "San Diego County" if i == "06073" else data.name("puma", i))
level = "county" if area == "06073" else "puma"

sel = a[(a["level"] == level) & (a["id"] == area) & (a["coverage"] == cov)]
r = sel[sel["component"] == comp].iloc[0]

k = st.columns(4)
k[0].metric("Annual cost", fmt_value(r["cost_musd"], "musd"))
k[1].metric("Extremely short → Short", f"{int(r['ext_to_short']):,}")
k[2].metric("Short → Covered", f"{int(r['short_to_covered']):,}")
k[3].metric("Households moved up per $1M", f"{r['moved_per_musd']:.1f}")
st.caption(f"Before aid in this area: {int(r['extreme_before']):,} extremely short and "
           f"{int(r['short_before']):,} short households.")

st.plotly_chart(charts.aid_compare(sel, f"Efficiency of each kind of aid at {cov:.0%} coverage"),
                use_container_width=True, config=NOBAR)
st.info("In the budget math a dollar is a dollar, so most kinds of aid move about the same number of "
        "households per $1M. What differs is **who** each helps (childcare only reaches families with "
        "kids) and which programs actually exist in an area.", icon=":material/lightbulb:")
st.caption("Method: aid lowers the required budget; required gross income falls by aid x (budget with tax / "
           "budget before tax), an approximation of the tax effect.")
