"""Methodology & Data: definitions, sources and caveats."""

import streamlit as st

from src.config import METRICS
from src.state import require_data

data = require_data()

st.title("Data & Definitions")

st.markdown("""
### Data
- **Household Living Budget (HLB) synthetic population**, Data Science Alliance (2024 dollars):
  about 1.17 million synthetic households, each with household makeup, income and a basic-needs budget
  (housing, childcare, transportation, healthcare, food, broadband, other essentials, plus taxes).
- **Geography:** 2020 census tracts (about 4,000 people each) nested in 22 PUMAs (about 140,000 people each).
  PUMA outlines are built by merging their tracts, so the two always line up.
- **Healthy Places Index 3.0** (optional): Public Health Alliance of Southern California, 2022 release
  (mostly 2015 to 2019 data), downloaded on 2020 tracts from the HPI API and matched by tract id.

- **Resource Finder** (pilot: Downtown & East Village): restaurants and meal sites from OpenStreetMap;
  encampment reports from the City of San Diego Get It Done open data, grouped into about 200 m hot spots;
  SNAP stores from the USDA Retailer Locator; licensed childcare centers from SANDAG; rent by ZIP from the
  Zillow Observed Rent Index; HUD affordable housing (tax-credit, public housing and HUD-assisted properties); HRSA community health center sites; SANDAG transit stops; optional rental listings from RentCast. Leftover posts are demo data unless
  entered in the app.

### Definitions
- **Below budget (short):** income is less than the HLB.
- **Hidden need:** below budget but at or above 225% of the federal poverty line.
- **Tiers:** Covered · Near miss (covers budget by less than 10%) · Short (up to 50% below) ·
  Extremely short (over 50% below) · Crisis ($0 income for the year, including reported losses).
- **Poverty line:** 2024 HHS guidelines, $15,060 for one person plus $5,380 per extra person.
- **Small tracts:** tracts under 100 households are flagged as unreliable. Rates used for ranking are
  stabilised by pulling small tracts toward their PUMA average (empirical Bayes).
- **Color scale:** 5 equal-count groups (quintiles) from least to most severe.

### Caveats
- The population is **synthetic**: modelled households, not real people. Use it for patterns and places,
  not individual cases.
- **Homeowners are assigned market rent**, and **childcare is charged whenever children are present**,
  so the budget can overstate need for some households.
- Other San Diego studies (United Way Real Cost Measure) put the share struggling at about **1 in 3 households**,
  versus 44% here. Treat levels as a higher-end estimate; comparisons between places are more robust.
- Incomes come from census survey records that are only geographically detailed at the PUMA level, so
  income differences between tracts within a PUMA may be understated.
""")

st.subheader("Every metric in the app")
rows = "".join(f"<tr><td><b>{m.label}</b></td><td>{m.group}</td><td>{m.description}</td></tr>"
               for m in METRICS if m.key in data.tract.columns)
st.html(f"""<style>.mt {{width:100%; border-collapse:collapse; font-size:.92rem; line-height:1.4;}}
.mt th {{text-align:left; font-size:.75rem; text-transform:uppercase; letter-spacing:.08em; color:#6b7280;
  border-bottom:2px solid #e3e8ef; padding:8px 10px;}}
.mt td {{border-bottom:1px solid #eef0f3; padding:8px 10px; vertical-align:top;}}
.mt td:nth-child(1) {{width:32%;}} .mt td:nth-child(2) {{width:12%; color:#5b6470; white-space:nowrap;}}</style>
<table class="mt"><thead><tr><th>Metric</th><th>Category</th><th>Meaning</th></tr></thead><tbody>{rows}</tbody></table>""")

st.caption("Built by the USD MSBA Data for Social Good team with the Data Science Alliance, Fall 2026.")
