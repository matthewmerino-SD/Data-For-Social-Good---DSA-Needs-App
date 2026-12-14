"""Income segments: recalculate every map metric for a chosen slice of households.

Income is measured as a share of each household's OWN living budget (income ÷ HLB),
so the budget (100%), extreme (50%) and near-miss (110%) lines are the same for everyone.
The poverty line depends on household size, so on this axis it sits at a different
place for each household; the chart marks where it falls for the typical household.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import COUNTY_ID, MIN_RELIABLE_HH, PROCESSED
from .metrics import EXTREME, NEAR_MISS, area_metrics, derive, tier_table

HH_FILE = PROCESSED / "households.npz"
RANGE_MAX = 2.0     # slider/chart top: 200% of budget and above share one bar
BIN = 0.05          # 5-point bars
MIN_SEGMENT_HH = 30  # tracts with fewer households in a segment are flagged unreliable

ALL, POV_NM, CUSTOM = "All households", "Poverty line to near miss", "Custom income range"
PRESETS = [ALL, POV_NM, CUSTOM]
PRESET_HELP = {
    ALL: "Every household in the county.",
    POV_NM: "Households earning at least their poverty line but less than 110% of their living budget: "
            "the group poverty measures miss, plus those barely covering basics. Each household is checked "
            "against its own poverty line (which depends on household size), so the blue bars, which start at "
            "the typical household's poverty line, are approximate.",
    CUSTOM: "Pick any income range, as a share of each household's own living budget.",
}


def available():
    return HH_FILE.exists()


def load_households(tract_puma):
    """tract_puma: Series tract id -> PUMA id (from tract_metrics)."""
    z = np.load(HH_FILE, allow_pickle=False)
    cols = {k: z[k] for k in z.files}
    geoid = cols.pop("geoid_cats")[cols.pop("geoid_codes")]
    df = pd.DataFrame(cols)
    df["geoid"] = geoid.astype(object)
    df["puma"] = tract_puma.reindex(geoid).to_numpy().astype(object)
    df["county"] = COUNTY_ID
    df = derive(df)
    df["ratio"] = df["income_to_budget"].astype("float32")
    df["pov_ratio"] = (df["fpl"] / df["hlb_year"]).astype("float32")
    return df


def segment_mask(df, preset, lo=0.0, hi=RANGE_MAX):
    if preset == POV_NM:
        return (df["hh_income"] >= df["fpl"]) & (df["ratio"] < NEAR_MISS)
    if preset == CUSTOM:
        m = df["ratio"] >= lo
        if hi < RANGE_MAX:  # the top of the slider means "and above"
            m &= df["ratio"] < hi
        return m
    return pd.Series(True, index=df.index)


def histogram(df, mask):
    """Counts per 5-point bar of income-to-budget, for all households and the selected ones."""
    edges = np.round(np.arange(0, RANGE_MAX + BIN, BIN), 2)
    r = df["ratio"].clip(lower=0, upper=RANGE_MAX).to_numpy()
    idx = np.minimum((r / BIN).astype(int), len(edges) - 2)
    n = len(edges) - 1
    all_c = np.bincount(idx, minlength=n)
    sel_c = np.bincount(idx[mask.to_numpy()], minlength=n)
    return pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "all": all_c, "selected": sel_c})


def markers(df):
    """Reference lines for the chart (as income ÷ budget)."""
    return {
        "Poverty line (typical household)": float(df["pov_ratio"].median()),
        "Extremely short": EXTREME,
        "Budget line": 1.0,
        "Near miss": NEAR_MISS,
    }


def segment_data(data, df, mask):
    """Return a copy of AppData whose tables describe only the selected households.
    Place-based columns (names, cost index, HPI) are kept from the full data."""
    sub = df[mask.to_numpy()]
    keep_puma = [c for c in ["name", "cost_index", "hpi_pctile"] if c in data.puma.columns]
    keep_tract = [c for c in ["name", "puma", "cost_index", "hpi_pctile"] if c in data.tract.columns]

    puma = area_metrics(sub, "puma").reindex(data.puma.index)
    puma = puma.join(data.puma[keep_puma])
    tract = area_metrics(sub, "geoid").reindex(data.tract.index)
    tract = tract.join(data.tract[keep_tract])
    tract["households"] = tract["households"].fillna(0)
    puma["households"] = puma["households"].fillna(0)
    tract["reliable"] = data.tract["reliable"] & (tract["households"] >= MIN_SEGMENT_HH)
    tract["pct_short_shrunk"] = tract["pct_short"]
    county_tbl = area_metrics(sub, "county")
    county = county_tbl.iloc[0].copy() if len(county_tbl) else data.county * np.nan
    county["cost_index"] = 100.0
    tiers = tier_table(sub, [("county", "county"), ("puma", "puma"), ("tract", "geoid")])
    tiers["id"] = tiers["id"].astype(str)
    return replace(data, puma=puma, tract=tract, county=county, tiers=tiers)
