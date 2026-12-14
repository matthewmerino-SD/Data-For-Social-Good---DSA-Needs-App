"""
Data for Social Good: budget components as % and aid "what-if" simulation

Part 1: each budget component as a % of the household's pre-tax budget
Part 2: what-if: if aid covers a component (fully or 50%), how many households move
        Extremely short -> Short, and Short -> Not short? And how many moves per $1M?
Part 3: does adding the component % variables improve the prediction model?

Why a simulation and not a model for Part 2: shortfall is a formula
(hlb_year - hh_income), so we can compute the effect of aid exactly instead of
estimating it. Aid lowers required costs; required gross income falls by
aid x (hlb_year / hlb_no_tax_year), an approximation of the tax gross-up.

Aid is given only to households that are short (targeted aid).

How to run in PyCharm:  pip install pandas scikit-learn
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

DATA_PATH = Path("san_diego_ca_hlb_hackathon_2024_20260811.csv")
OUT_DIR = Path("outputs")
SEED = 42

COMPONENTS = {
    "housing_cost_month": "Housing", "transp_cost_month": "Transportation",
    "healthcare_cost_month": "Healthcare", "food_cost_month": "Food",
    "other_cost_month": "Other", "childcare_cost_month": "Childcare",
    "broadband_cost_month": "Broadband",
}
COVER_LEVELS = [1.0, 0.5]  # share of the component that aid pays for
LABELS = {0: "Not short", 1: "Short", 2: "Extremely short"}
INCOME_ORDER = [
    "Less than $15,000", "$15,000 to $24,999", "$25,000 to $34,999",
    "$35,000 to $49,999", "$50,000 to $74,999", "$75,000 to $99,999",
    "$100,000 to $149,999", "$150,000 to $199,999", "$200,000 or more",
]
HOUSEHOLD = ["no_adult", "no_teenager", "no_schooler", "no_preschooler",
             "no_toddler", "no_infant", "hh_size"]


def status(required, income):
    gap = ((required - income) / required).clip(lower=0)
    return np.select([gap > 0.5, gap > 0], [2, 1], 0)


def hh_type(df):
    kids = df[["no_teenager", "no_schooler", "no_preschooler", "no_toddler", "no_infant"]].sum(axis=1)
    return np.select(
        [df["no_adult"] == 0, (df["no_adult"] == 1) & (kids == 0), kids == 0, df["no_adult"] == 1],
        ["No adult 19+", "1 adult, no kids", "2+ adults, no kids", "1 adult with kids"],
        "2+ adults with kids")


def load():
    df = pd.read_csv(DATA_PATH, dtype={"geoid": str, "puma": str}, low_memory=False)
    df["status"] = status(df["hlb_year"], df["hh_income"])
    df["gross_up"] = df["hlb_year"] / df["hlb_no_tax_year"]
    for col, name in COMPONENTS.items():
        df[f"pct_{name.lower()}"] = df[col] * 12 / df["hlb_no_tax_year"]
    df["hh_type"] = hh_type(df)
    return df


# ---------------------------------------------------------------- part 1
def component_shares(df):
    print("=" * 70 + "\nPART 1: each component as % of the pre-tax budget (household average)\n" + "=" * 70)
    pct = [f"pct_{n.lower()}" for n in COMPONENTS.values()]
    t = df.groupby(df["status"].map(LABELS))[pct].mean()
    t.columns = list(COMPONENTS.values())
    t = t.loc[list(LABELS.values())]
    print(t.map("{:.1%}".format).to_string())
    t.to_csv(OUT_DIR / "component_pct_by_status.csv")


# ---------------------------------------------------------------- part 2
def simulate(df):
    print("\n" + "=" * 70 + "\nPART 2: aid what-if (aid to short households only)\n" + "=" * 70)
    short = df["status"] > 0
    base = df["status"].value_counts().reindex([0, 1, 2], fill_value=0)
    print("Baseline households:", {LABELS[k]: f"{v:,}" for k, v in base.items()})

    rows, type_rows = [], []
    for cover in COVER_LEVELS:
        for col, name in COMPONENTS.items():
            aid_year = np.where(short, df[col] * 12 * cover, 0)
            new_required = df["hlb_year"] - aid_year * df["gross_up"]
            new = status(new_required, df["hh_income"])
            ext_to_short = ((df["status"] == 2) & (new == 1)).sum()
            ext_to_none = ((df["status"] == 2) & (new == 0)).sum()
            short_to_none = ((df["status"] == 1) & (new == 0)).sum()
            cost = aid_year.sum()
            moved_out_extreme = ext_to_short + ext_to_none
            rows.append({
                "aid covers": f"{cover:.0%} of {name}",
                "annual cost $M": cost / 1e6,
                "Extreme -> Short": ext_to_short,
                "Extreme -> Not short": ext_to_none,
                "Short -> Not short": short_to_none,
                "left extreme per $1M": moved_out_extreme / cost * 1e6 if cost else 0,
                "any upgrade per $1M": (moved_out_extreme + short_to_none) / cost * 1e6 if cost else 0,
            })
            if cover == 1.0:
                ext = df["status"] == 2
                g = pd.DataFrame({"hh_type": df["hh_type"], "ext": ext, "left": ext & (new < 2)})
                by = g.groupby("hh_type")[["ext", "left"]].sum()
                for t, r in by.iterrows():
                    type_rows.append({"hh_type": t, "component": name,
                                      "pct of extreme lifted": r["left"] / r["ext"] if r["ext"] else 0})

    res = pd.DataFrame(rows)
    fmt = {"annual cost $M": "{:,.0f}".format, "left extreme per $1M": "{:,.1f}".format,
           "any upgrade per $1M": "{:,.1f}".format}
    for c in ["Extreme -> Short", "Extreme -> Not short", "Short -> Not short"]:
        fmt[c] = "{:,}".format
    print(res.to_string(index=False, formatters=fmt))
    res.to_csv(OUT_DIR / "aid_simulation.csv", index=False)

    tt = pd.DataFrame(type_rows).pivot(index="hh_type", columns="component", values="pct of extreme lifted")
    print("\nFully covering one component: % of each type's EXTREMELY short households lifted out of extreme")
    print(tt[list(COMPONENTS.values())].map("{:.0%}".format).to_string())
    tt.to_csv(OUT_DIR / "aid_simulation_by_hh_type.csv")


# ---------------------------------------------------------------- part 3
def model_with_shares(df):
    print("\n" + "=" * 70 + "\nPART 3: does adding component % improve prediction?\n" + "=" * 70)
    d = df.sample(300_000, random_state=SEED).copy()
    d["income_band"] = pd.Categorical(d["hh_income_cat"], INCOME_ORDER, ordered=True).codes
    d["tract_rent"] = d.groupby("geoid")["housing_cost_month"].transform("median")
    pct = [f"pct_{n.lower()}" for n in COMPONENTS.values()]
    sets = {
        "Base (makeup + rent + income bracket)": HOUSEHOLD + ["tract_rent", "income_band"],
        "Base + component %": HOUSEHOLD + ["tract_rent", "income_band"] + pct,
    }
    tr, te = train_test_split(d, test_size=0.25, stratify=d["status"], random_state=SEED)
    for name, feats in sets.items():
        m = HistGradientBoostingClassifier(max_iter=300, random_state=SEED).fit(tr[feats], tr["status"])
        acc = (m.predict(te[feats]) == te["status"]).mean()
        print(f"{name:<42} accuracy {acc:.1%}")
    sub = te.sample(20_000, random_state=SEED)
    imp = permutation_importance(m, sub[feats], sub["status"], n_repeats=3, random_state=SEED)
    print("\nImportance with component %:")
    print(pd.Series(imp.importances_mean, index=feats).sort_values(ascending=False)
          .map("{:.3f}".format).to_string())


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = load()
    component_shares(df)
    simulate(df)
    model_with_shares(df)


if __name__ == "__main__":
    main()
