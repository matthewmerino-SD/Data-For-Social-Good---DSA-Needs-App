"""Household flags and area metrics, shared by scripts/build_data.py and the live segment filter.

Every household-level rule lives here, so the prebuilt tables and the app's filtered
recalculations always use the same definitions.
"""

import numpy as np
import pandas as pd

from .config import COMPONENTS, TIERS

FPL_BASE, FPL_PER_EXTRA = 15_060, 5_380  # 2024 HHS poverty guidelines
NEAR_MISS = 1.10       # covers budget by less than 10%
EXTREME = 0.50         # income below half of the budget
HIDDEN_FPL = 2.25      # funders' common cutoff: 225% of the poverty line


def derive(df):
    """Add flags from base columns: hh_income, hlb_year, hh_size, *_cost_month, has_under6."""
    inc = df["hh_income"]
    df["short"] = (inc < df["hlb_year"]).astype("int8")
    df["short_people"] = df["hh_size"] * df["short"]
    df["income_to_budget"] = inc / df["hlb_year"]
    df["gap_year"] = (df["hlb_year"] - inc).clip(lower=0)
    gap_pct = df["gap_year"] / df["hlb_year"]
    df["extreme"] = (gap_pct > 1 - EXTREME).astype("int8")
    df["zero_income"] = (inc <= 0).astype("int8")
    df["near_miss"] = df["income_to_budget"].between(1.0, NEAR_MISS, inclusive="left").astype("int8")

    df["fpl"] = FPL_BASE + FPL_PER_EXTRA * (df["hh_size"].astype("int32") - 1)
    df["below_225"] = (inc < HIDDEN_FPL * df["fpl"]).astype("int8")
    df["hidden_need"] = ((df["short"] == 1) & (df["below_225"] == 0)).astype("int8")

    pos = inc.where(inc > 0)
    df["hb50"] = (np.where(inc > 0, df["housing_cost_month"] * 12 / pos, np.inf) > 0.5).astype("int8")
    df["cb7"] = (np.where(inc > 0, df["childcare_cost_month"] * 12 / pos, np.inf) > 0.07).astype("int8")

    df["tier"] = np.select(
        [df["zero_income"] == 1, gap_pct > 1 - EXTREME, gap_pct > 0, df["near_miss"] == 1],
        TIERS[:0:-1], TIERS[0])  # Crisis, Extremely short, Short, Near miss / else Covered
    return df


def area_metrics(df, key):
    g = df.groupby(key, observed=True)
    out = pd.DataFrame({
        "households": g.size(),
        "people": g["hh_size"].sum(),
        "pct_short": g["short"].mean(),
        "pct_short_people": g["short_people"].sum() / g["hh_size"].sum(),
        "pct_hidden": g["hidden_need"].mean(),
        "below_225fpl": g["below_225"].mean(),
        "pct_near_miss": g["near_miss"].mean(),
        "pct_extreme": g["extreme"].mean(),
        "pct_crisis": g["zero_income"].mean(),
        "median_income": g["hh_income"].median(),
        "median_income_to_budget": g["income_to_budget"].median(),
        "total_gap_musd": g["gap_year"].sum() / 1e6,
        "pct_housing_burden50": g["hb50"].mean(),
        "pct_with_kids_under6": g["has_under6"].mean(),
    })
    out["hidden_gap"] = out["pct_short"] - out["below_225fpl"]
    out["median_gap"] = df[df["short"] == 1].groupby(key, observed=True)["gap_year"].median()
    cc = df[df["childcare_cost_month"] > 0]
    out["pct_childcare_burden7"] = cc.groupby(key, observed=True)["cb7"].mean()

    # Burden: median share of income spent on each cost (households with income and that cost)
    pos = df[df["hh_income"] > 0]
    for stem, _ in COMPONENTS:
        col = f"{stem}_cost_month"
        has = pos[pos[col] > 0]
        out[f"burden_{stem}"] = (has[col] * 12 / has["hh_income"]).groupby(has[key], observed=True).median()

    budget_month = g["hlb_no_tax_year"].sum() / 12
    for stem, _ in COMPONENTS:
        col = f"{stem}_cost_month"
        out[f"share_{stem}"] = g[col].sum() / budget_month
        out[f"avg_{stem}"] = g[col].mean()
    out.index.name = "id"
    return out


def tier_table(df, levels):
    """levels: list of (level_name, column). Returns long table level, id, tier, households."""
    rows = []
    for level, key in levels:
        t = df.groupby([key, "tier"], observed=True).size().rename("households").reset_index()
        t.columns = ["id", "tier", "households"]
        t.insert(0, "level", level)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)
