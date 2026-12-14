"""Healthy Places Index (HPI) vs living-budget need: the numbers behind the Hidden Need page.
Pure pandas, so every figure can be checked outside Streamlit."""

import numpy as np
import pandas as pd

HEALTHY_DEFAULT = 50      # HPI percentile at or above this = "looks healthy" (better than half of CA)
NEED_Q_DEFAULT = 0.75     # top quarter of tracts by share below budget = "high need"
LOW_HPI = 25              # common "disadvantaged" rule: bottom quarter of HPI

GROUPS = ["Hidden need", "Known need", "Healthy on both", "Low HPI, lower need"]
GROUP_COLORS = {"Hidden need": "#b30000", "Known need": "#fc8d59",
                "Healthy on both": "#9ecae1", "Low HPI, lower need": "#bdbdbd"}
GROUP_HELP = {
    "Hidden need": "HPI says healthy, but many households are short of budget",
    "Known need": "HPI and the living budget agree: high need",
    "Healthy on both": "HPI says healthy and few households are short",
    "Low HPI, lower need": "HPI flags the area, but fewer households are short than in the top quarter",
}


def frame(tract):
    """Reliable tracts with an HPI score, plus household counts for each group."""
    t = tract[tract["reliable"] & tract["hpi_pctile"].notna()].copy()
    t["short_hh"] = t["pct_short"] * t["households"]
    t["short_ppl"] = t["pct_short_people"] * t["people"]
    t["hidden_hh"] = t["pct_hidden"] * t["households"]
    t["extreme_hh"] = t["pct_extreme"] * t["households"]
    return t


def classify(t, healthy_cut=HEALTHY_DEFAULT, need_q=NEED_Q_DEFAULT):
    high = t["pct_short"] >= t["pct_short"].quantile(need_q)
    healthy = t["hpi_pctile"] >= healthy_cut
    return pd.Series(np.select([healthy & high, ~healthy & high, healthy & ~high], GROUPS[:3], GROUPS[3]),
                     index=t.index)


def headline(t, healthy_cut=HEALTHY_DEFAULT):
    healthy = t["hpi_pctile"] >= healthy_cut
    low = t["hpi_pctile"] < LOW_HPI
    tot = {k: t[k].sum() for k in ["short_hh", "short_ppl", "hidden_hh", "extreme_hh"]}
    return {
        "tracts": len(t),
        "short_in_healthy_share": t.loc[healthy, "short_hh"].sum() / tot["short_hh"],
        "short_in_healthy_hh": t.loc[healthy, "short_hh"].sum(),
        "short_in_healthy_ppl": t.loc[healthy, "short_ppl"].sum(),
        "hidden_in_healthy_share": t.loc[healthy, "hidden_hh"].sum() / tot["hidden_hh"],
        "low_hpi_reach_short": t.loc[low, "short_hh"].sum() / tot["short_hh"],
        "low_hpi_reach_extreme": t.loc[low, "extreme_hh"].sum() / tot["extreme_hh"],
        "low_hpi_reach_hidden": t.loc[low, "hidden_hh"].sum() / tot["hidden_hh"],
        "low_hpi_tracts": int(low.sum()),
        "missed_by_low_hpi_hh": t.loc[~low, "short_hh"].sum(),
        "corr_short": t["hpi_pctile"].corr(t["pct_short"]),
        "r2_short": r2(t["pct_short"], t[["hpi_pctile"]]),
        "r2_hidden": r2(t["pct_hidden"], t[["hpi_pctile"]]),
        "r2_plus": r2(t["pct_short"], t[["hpi_pctile", "cost_index", "pct_with_kids_under6", "burden_housing"]]),
    }


def by_quartile(t):
    q = pd.cut(t["hpi_pctile"], [0, 25, 50, 75, 100.01], right=False,
               labels=["0–25 (least healthy)", "25–50", "50–75", "75–100 (healthiest)"])
    g = t.groupby(q, observed=True).agg(tracts=("households", "size"), short=("short_hh", "sum"),
                                        hidden=("hidden_hh", "sum"), households=("households", "sum"))
    g["share_of_short"] = g["short"] / g["short"].sum()
    g["pct_short"] = g["short"] / g["households"]
    return g


def why(t, groups):
    """Average profile of high-need tracts HPI rates healthy vs. rates low."""
    cols = {"median_income": "Median household income", "below_225fpl": "Below 225% of poverty line",
            "cost_index": "Cost index (county = 100)", "share_housing": "Housing share of budget",
            "burden_housing": "Median rent as % of income", "pct_hidden": "Hidden need (share of households)",
            "pct_short": "Below budget (share of households)", "hpi_pctile": "HPI percentile"}
    a = t[groups == "Hidden need"][list(cols)].mean()
    b = t[groups == "Known need"][list(cols)].mean()
    return pd.DataFrame({"label": cols.values(), "hidden": a.values, "known": b.values,
                         "county": t[list(cols)].mean().values}, index=list(cols))


def r2(y, X):
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
