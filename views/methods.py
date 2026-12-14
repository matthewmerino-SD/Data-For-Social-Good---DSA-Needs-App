"""Models & Methods: how every number and model in the app works, in plain language."""

import pandas as pd
import streamlit as st

from src.metrics import EXTREME, FPL_BASE, FPL_PER_EXTRA, HIDDEN_FPL, NEAR_MISS
from src.state import require_data

data = require_data()
s = data.summary

st.title("Models & Methods")
st.markdown("How each number, map color and model in this app is produced. Each section starts with the "
            "plain-language idea, then the detail. Model results come from the scripts in `analysis/`.")


def section(title, idea, body):
    st.subheader(title)
    st.markdown(f"**The idea:** {idea}")
    with st.expander("How it works", expanded=False):
        st.markdown(body)


section(
    "1. The core measure: income vs. a living budget",
    "A household is **below budget** when its income is less than what basic needs cost where it lives.",
    f"""
- The **Household Living Budget (HLB)** adds up monthly costs for housing, childcare, transportation, healthcare,
  food, broadband and other essentials, then grosses up for the taxes owed on that income. It comes from the
  Data Science Alliance's synthetic population, built with the University of Virginia HLB method.
- **Below budget:** `income < HLB`. Both sides are gross annual income in 2024 dollars.
- **Shortfall:** `HLB − income` (zero if covered). **Income-to-budget ratio:** `income ÷ HLB`.
- Result: **{s['pct_short']:.1%}** of households ({s['short_households']:,}) are below budget.
""")

section(
    "2. Need tiers: how far short",
    "Not all need is the same. A household $2,000 short needs different help than one $40,000 short.",
    f"""
| Tier | Rule (income ÷ budget) | Why this line |
|---|---|---|
| Crisis | income $0 or a loss | No income this year; often a short-term shock |
| Extremely short | below {EXTREME:.0%} | UVA HLB paper's "below half the amount necessary"; mirrors the Census "deep poverty" bin (under 0.50) |
| Short | {EXTREME:.0%} to 100% | Below budget |
| Near miss | 100% to {NEAR_MISS:.0%} | Covers the budget by less than 10%: one setback away |
| Covered | {NEAR_MISS:.0%} and above | |

The UVA paper bins income-to-HLB ratios the same way as the Census poverty-ratio table (C17002), whose first
band above 1.0 is 1.00 to 1.24. Near miss could be widened to 125% to match it exactly.
""")

section(
    "3. Hidden need: what the poverty line misses",
    f"Households **below budget but above {HIDDEN_FPL:.0%} of the federal poverty line**, a cutoff many funders use.",
    f"""
- Poverty line: 2024 HHS guidelines, **${FPL_BASE:,} for one person plus ${FPL_PER_EXTRA:,} per extra person**,
  the same everywhere in the US.
- Hidden need = below budget **and** income ≥ {HIDDEN_FPL:.0%} × poverty line.
- Everyone below {HIDDEN_FPL:.0%} of poverty is also below budget, so hidden need is exactly
  (share below budget) − (share below {HIDDEN_FPL:.0%} of poverty).
- Result: **{s['hidden_people']:,} people** ({s['hidden_households']:,} households).
""")

section(
    "4. Geography, small areas and map colors",
    "We work at the neighborhood (census tract) level because big-area averages hide pockets of need.",
    """
- **Tracts:** 732 neighborhoods of about 4,000 people (2020 boundaries). **PUMAs:** 22 areas of about
  140,000 people, made of whole tracts, so tract and PUMA outlines line up exactly.
- **Small tracts:** under 100 households are flagged as unreliable. For rankings, their rates are pulled toward
  their PUMA's rate with **empirical Bayes shrinkage** (a beta-binomial prior estimated from the spread between
  tracts). Only the 5 tiniest tracts move noticeably.
- **Map colors:** 5 equal-count groups (quintiles), light to dark red = less to more severe. For measures where
  low is worse (income, HPI), the scale flips.
- **Healthy Places Index:** HPI 3.0 (2022 release), downloaded on 2020 tracts from the HPI API and matched by tract id (714 of 732 tracts). It is a comparison layer, not a model input.
""")

section(
    "5. Cost of place and burden",
    "Separate what an area costs from who lives there, and show how much of income each cost takes.",
    """
- **Cost index:** the pre-tax monthly budget for the *same* family (2 adults, 2 kids) in every tract, using that
  tract's rent, transport and broadband costs, indexed to the county median = 100. Without it, an area full of
  large families would look "expensive" just because big households cost more.
- **Burden:** median share of income a cost takes (households with income and that cost). Housing also has the HUD
  severe-burden flag (rent over 50% of income); childcare has the federal 7%-of-income benchmark.
""")

section(
    "6. Income segments (Map Explorer filter)",
    "Recalculate the whole map for a slice of households, e.g. only those between the poverty line and near miss.",
    f"""
- The chart's axis is **income as a % of each household's own budget**, so the budget (100%), extreme ({EXTREME:.0%})
  and near-miss ({NEAR_MISS:.0%}) lines are the same for everyone.
- The poverty line depends on household size, so it sits at a different point for each household. The chart marks
  the typical household's (about 25%); the "Poverty line to near miss" preset checks each household exactly.
- Every metric is recomputed from the household rows (`data/processed/households.npz`) with the same code used to
  build the main tables (`src/metrics.py`).
""")

section(
    "7. Aid simulator",
    "If aid paid part of one cost for every short household, how many would move up a tier, and at what price?",
    """
- Aid lowers the required budget by the aid amount, grossed up for tax: `aid × (HLB with tax ÷ HLB before tax)`.
- Tiers are recomputed and households moving Extremely short → Short and Short → Covered are counted.
- Finding: most kinds of aid move about **20 households per $1M**, because in the budget math a dollar is a dollar.
  Childcare is lower (about 12 per $1M) because it reaches families who are furthest short. What differs is
  *who* each kind of aid reaches.
""")

st.subheader("8. Predictive models: can we spot who is short?")
st.markdown("**The idea:** using only what a nonprofit could ask at intake (household makeup, neighborhood and an "
            "income *bracket*, not exact income), predict whether a household is **not short, short, or extremely "
            "short**.")
with st.expander("How it works", expanded=False):
    st.markdown("""
- **Why not exact income?** Being short is a formula (income < budget). Given exact income and the budget, any
  model scores about 100% and learns nothing. We only allow realistic intake information.
- **Models:** multinomial **logistic regression** (income bracket and PUMA as dummy variables, log of dollar
  amounts) and **gradient boosting** (scikit-learn `HistGradientBoostingClassifier`, 300 trees).
- **Validation:** 75/25 stratified train/test split on a 300,000-household sample; accuracy, AUC (how well risk is
  ranked, 0.5 = coin flip, 1.0 = perfect) and recall (share of extremely short households caught).
""")
    st.dataframe(pd.DataFrame([
        ["Gradient boosting", "Makeup + area + income bracket", "94.7%", "0.998", "94.7%"],
        ["Logistic regression", "Makeup + area + income bracket", "93.7%", "0.997", "93.8%"],
        ["Gradient boosting", "Makeup + area only (no income)", "61.7%", "0.748", "30%"],
    ], columns=["Model", "Information used", "Accuracy", "AUC (extremely short)", "Extremely short caught"]),
        hide_index=True, use_container_width=True)
    st.markdown("""
- **Takeaway:** asking for an income bracket is enough to screen accurately. Without income, location and
  household makeup can show *where* need clusters but not *which* family is short.
- **Threshold:** flagging anyone with a 30%+ predicted chance of being extremely short catches **97.4%** of them,
  and 92.5% of flagged households really are. Missing a family costs more than a false alarm.
- **Geography:** without income, describing location at tract level instead of county level more than doubles
  the share of extremely short households caught (13% → 30%).
- **$0-income households** can be given 3× weight so the model prioritises them (raises their catch rate to about 58%
  without income).
""")

st.subheader("9. Log-log regressions: what moves need?")
st.markdown("**The idea:** each coefficient is an **elasticity**: the % change in need for a 1% change in a cost "
            "or income. This gives funder-friendly sentences like *\"10% higher rent means about 5% more households "
            "short.\"*")
with st.expander("How it works", expanded=False):
    st.markdown("OLS with robust (HC1) standard errors; variance inflation factors checked (all under 4). "
                "Descriptive, not causal: the budget is built from these same costs.")
    st.dataframe(pd.DataFrame([
        ["Tract (727 tracts, R² 0.87)", "Median income", "−0.96", "10% higher income → 9.6% lower share short"],
        ["Tract", "Rent", "+0.46", "10% higher rent → 4.6% higher share short"],
        ["Tract", "Transport cost per adult", "+0.28", "10% higher → 2.8% higher share short"],
        ["Tract", "Share of households with kids under 6", "+2.07", "+10 points → about 23% higher share short"],
        ["Household (short only, R² 0.48)", "Income", "−0.77", "10% more income → 7.7% smaller shortfall"],
        ["Household", "Rent", "+1.05", "10% higher rent → 10.5% bigger shortfall"],
        ["Household", "Each extra adult / kid", "+0.24 / +0.15", "about 27% / 17% bigger shortfall"],
    ], columns=["Model", "Variable", "Coefficient", "Plain-language reading"]), hide_index=True,
        use_container_width=True)

st.subheader("10. Checks and limitations")
st.markdown(f"""
- **Validated:** no missing values or duplicate households; every budget equals the sum of its parts; every
  below-budget flag recomputes exactly.
- **Synthetic data:** modelled households, not real people. Use it for places and patterns, not individuals.
- **Higher-end estimate:** {s['pct_short']:.0%} of households here vs about 1 in 3 in the United Way Real Cost
  Measure, partly because homeowners are assigned market rent and childcare is charged whenever children are present.
- **Income detail:** incomes come from census survey records detailed only to the PUMA level, so differences between
  tracts within a PUMA may be understated.
""")
