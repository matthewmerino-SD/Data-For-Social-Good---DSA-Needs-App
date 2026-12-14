"""
Data for Social Good: data transformations + enriched tables

Household-level columns added
  income_to_budget      hh_income / hlb_year  (1.0 = breaks even)
  near_miss             covers budget, but by less than 10% (ratio 1.0 to 1.1)
  hidden_need           short of budget AND income at or above 225% FPL
  after_tax_residual    hh_income - taxes_on_actual_income_year - hlb_no_tax_year
  housing_burden        required rent / income (HUD: >30% burdened, >50% severe)
  childcare_burden      childcare / income (federal benchmark: 7%)
  equiv_income          hh_income / sqrt(hh_size)
  zero_income, tier     tier adds a "Crisis: $0 income" level above Extremely short
  under6_x_rent         interaction: has kids under 6 x tract rent
  rent_to_income_band   annual rent / income-bracket midpoint

Tract-level table
  people-weighted and household rates, hidden-need gap, near-miss share,
  fixed-household cost index (2 adults + 2 kids), small-tract shrinkage toward
  the PUMA rate (empirical Bayes), and 0-100 percentile ranks.

Outputs: outputs/households_enriched.csv.gz, outputs/tract_enriched.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("san_diego_ca_hlb_hackathon_2024_20260811.csv")
OUT_DIR = Path("outputs")
SEED = 42
ZERO_INCOME_WEIGHT = 3  # model sample weight for $0-income households (1 = no extra weight)

FPL_BASE, FPL_PER_EXTRA = 15_060, 5_380
KIDS = ["no_teenager", "no_schooler", "no_preschooler", "no_toddler", "no_infant"]
UNDER6 = ["no_preschooler", "no_toddler", "no_infant"]
HOUSEHOLD = ["no_adult"] + KIDS + ["hh_size"]
INCOME_ORDER = [
    "Less than $15,000", "$15,000 to $24,999", "$25,000 to $34,999",
    "$35,000 to $49,999", "$50,000 to $74,999", "$75,000 to $99,999",
    "$100,000 to $149,999", "$150,000 to $199,999", "$200,000 or more",
]
BAND_MIDPOINT = [7_500, 20_000, 30_000, 42_500, 62_500, 87_500, 125_000, 175_000, 250_000]


def header(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ================================================================ household
def household_features(df):
    inc = df["hh_income"]
    pos_inc = inc.where(inc > 0)  # burdens undefined at $0 income
    df["n_kids"] = df[KIDS].sum(axis=1)
    df["has_under6"] = (df[UNDER6].sum(axis=1) > 0).astype(int)
    df["fpl"] = FPL_BASE + FPL_PER_EXTRA * (df["hh_size"] - 1)
    df["income_pct_fpl"] = inc / df["fpl"]

    df["income_to_budget"] = inc / df["hlb_year"]
    df["short"] = (df["economically_vulnerable"] == 1).astype(int)
    df["near_miss"] = df["income_to_budget"].between(1.0, 1.1, inclusive="left").astype(int)
    df["hidden_need"] = ((df["short"] == 1) & (df["income_pct_fpl"] >= 2.25)).astype(int)
    df["after_tax_residual"] = inc - df["taxes_on_actual_income_year"] - df["hlb_no_tax_year"]
    df["housing_burden"] = df["housing_cost_month"] * 12 / pos_inc
    df["childcare_burden"] = (df["childcare_cost_month"] * 12 / pos_inc).where(df["childcare_cost_month"] > 0)
    df["equiv_income"] = inc / np.sqrt(df["hh_size"])
    df["zero_income"] = (inc <= 0).astype(int)

    gap = (1 - df["income_to_budget"]).clip(lower=0)
    df["tier"] = np.select(
        [df["zero_income"] == 1, gap > 0.5, gap > 0, df["near_miss"] == 1],
        ["5 Crisis ($0 income)", "4 Extremely short", "3 Short", "2 Near miss"],
        "1 Covered")

    df["tract_rent"] = df.groupby("geoid")["housing_cost_month"].transform("median")
    df["under6_x_rent"] = df["has_under6"] * df["tract_rent"]
    band = pd.Categorical(df["hh_income_cat"], INCOME_ORDER, ordered=True).codes
    df["income_band"] = band
    df["rent_to_income_band"] = df["tract_rent"] * 12 / np.array(BAND_MIDPOINT)[band.clip(0)]
    return df


def household_summary(df):
    header("HOUSEHOLD TRANSFORMATIONS")
    t = df.groupby("tier").agg(households=("synpop_hh_id", "size"), people=("hh_size", "sum"))
    t["share_hh"] = t["households"] / t["households"].sum()
    print(t.to_string(formatters={"households": "{:,}".format, "people": "{:,}".format,
                                  "share_hh": "{:.1%}".format}))
    hb = df["housing_burden"]
    print(f"\nHidden need (short, above 225% FPL): {df['hidden_need'].sum():,} households")
    print(f"Near miss (covering budget by <10%): {df['near_miss'].sum():,} households")
    print(f"Housing burden >30%: {(hb > 0.3).mean():.1%} of households | >50%: {(hb > 0.5).mean():.1%}")
    cb = df["childcare_burden"].dropna()
    print(f"Childcare burden >7% (households with childcare cost): {(cb > 0.07).mean():.1%}")
    s = df.loc[df["short"] == 1, "after_tax_residual"]
    print(f"After-tax residual, short households: median ${s.median():,.0f}")


# ================================================================ tract
def fixed_household_index(df):
    """Pre-tax monthly budget for 2 adults + 2 kids in every tract.
    Place-based parts (rent, transport, broadband) vary by tract; the rest use the
    county median for that household type."""
    ref = df[(df["no_adult"] == 2) & (df["n_kids"] == 2)]
    food = ref["food_cost_month"].median()
    health = ref["healthcare_cost_month"].median()
    childcare = ref["childcare_cost_month"].median()

    rent4 = df[df["hh_size_recode"] == 4].groupby("geoid")["housing_cost_month"].median()
    tract_puma = df.groupby("geoid")["puma"].first()
    puma_rent4 = rent4.groupby(tract_puma).median()
    rent4 = tract_puma.map(puma_rent4).where(~tract_puma.index.isin(rent4.index), rent4.reindex(tract_puma.index))
    transp = (df["transp_cost_month"] / df["no_adult"].clip(lower=1)).groupby(df["geoid"]).median() * 2
    bband = df.groupby("geoid")["broadband_cost_month"].median()

    total = rent4 + transp + bband + food + health + childcare + 0.2 * (food + rent4)
    return pd.DataFrame({"ref_budget_month": total,
                         "cost_index": total / total.median() * 100})


def shrink(k, n, group):
    """Empirical Bayes (beta-binomial) shrinkage of k/n toward the group (PUMA) rate."""
    p = k / n
    prior = (k.groupby(group).sum() / n.groupby(group).sum()).reindex(group).to_numpy()
    resid_var = np.var(p - prior)
    sampling_var = np.mean(prior * (1 - prior) / n)
    tau2 = max(resid_var - sampling_var, 1e-6)  # true between-tract variance
    m = np.mean(prior * (1 - prior)) / tau2       # prior strength in "households"
    return (k + m * prior) / (n + m), m


def tract_table(df):
    header("TRACT TRANSFORMATIONS")
    g = df.groupby("geoid")
    t = pd.DataFrame({
        "puma": g["puma"].first(),
        "households": g.size(),
        "people": g["hh_size"].sum(),
        "short_hh_rate": g["short"].mean(),
        "short_people_rate": df["hh_size"].where(df["short"] == 1, 0).groupby(df["geoid"]).sum() / g["hh_size"].sum(),
        "below_225fpl_rate": g["income_pct_fpl"].apply(lambda s: (s < 2.25).mean()),
        "hidden_need_rate": g["hidden_need"].mean(),
        "near_miss_rate": g["near_miss"].mean(),
        "crisis_rate": g["zero_income"].mean(),
        "median_income_to_budget": g["income_to_budget"].median(),
        "median_housing_burden": g["housing_burden"].median(),
    })
    t["hidden_need_gap"] = t["short_hh_rate"] - t["below_225fpl_rate"]
    t = t.join(fixed_household_index(df))
    t["short_rate_shrunk"], m = shrink(g["short"].sum(), t["households"], t["puma"])

    for c in ["short_rate_shrunk", "short_people_rate", "hidden_need_gap", "near_miss_rate",
              "cost_index", "median_housing_burden"]:
        t[f"pctile_{c}"] = (t[c].rank(pct=True) * 100).round(0)

    print(f"Shrinkage prior strength: {m:,.0f} households "
          f"(a tract with {m:,.0f} households is pulled halfway to its PUMA rate)")
    small = t["households"] < 100
    moved = (t["short_rate_shrunk"] - t["short_hh_rate"]).abs()
    print(f"Average shift from shrinkage: tracts <100 households {moved[small].mean():.1%}, "
          f"others {moved[~small].mean():.1%}")
    print(f"Short rate range raw {t['short_hh_rate'].min():.0%} to {t['short_hh_rate'].max():.0%}, "
          f"shrunk {t['short_rate_shrunk'].min():.0%} to {t['short_rate_shrunk'].max():.0%}")
    print(f"People-weighted vs household rate (county): "
          f"{df.loc[df['short'] == 1, 'hh_size'].sum() / df['hh_size'].sum():.1%} vs {df['short'].mean():.1%}")
    print(f"\nFixed-household (2 adults + 2 kids) pre-tax budget: "
          f"${t['ref_budget_month'].min():,.0f} to ${t['ref_budget_month'].max():,.0f} per month "
          f"(index {t['cost_index'].min():.0f} to {t['cost_index'].max():.0f}, county median = 100)")
    print(f"Correlation, cost index vs short rate: {t['cost_index'].corr(t['short_hh_rate']):.2f}")
    print("\nTop 10 tracts (100+ households) by hidden-need gap (short of budget minus below 225% FPL):")
    cols = ["puma", "households", "short_hh_rate", "below_225fpl_rate", "hidden_need_gap", "cost_index"]
    print(t[t["households"] >= 100].nlargest(10, "hidden_need_gap")[cols].to_string(formatters={
        "short_hh_rate": "{:.0%}".format, "below_225fpl_rate": "{:.0%}".format,
        "hidden_need_gap": "{:.0%}".format, "cost_index": "{:.0f}".format}))
    return t


# ================================================================ model check
def model_check(df):
    header(f"MODEL CHECK: new features + {ZERO_INCOME_WEIGHT}x weight on $0-income households")
    d = df.sample(300_000, random_state=SEED)
    gap = (1 - d["income_to_budget"]).clip(lower=0)
    y = np.select([gap > 0.5, gap > 0], [2, 1], 0)
    tr, te = train_test_split(d.index, test_size=0.25, stratify=y, random_state=SEED)
    y = pd.Series(y, index=d.index)
    base_b = HOUSEHOLD + ["tract_rent"]
    sets = {
        "B no income: base": base_b,
        "B no income: + interaction": base_b + ["has_under6", "under6_x_rent"],
        "A income bracket: base": base_b + ["income_band"],
        "A income bracket: + ratio features": base_b + ["income_band", "rent_to_income_band",
                                                        "has_under6", "under6_x_rent"],
    }
    w = np.where(d.loc[tr, "zero_income"] == 1, ZERO_INCOME_WEIGHT, 1.0)
    rows = []
    for name, f in sets.items():
        m = HistGradientBoostingClassifier(max_iter=300, random_state=SEED)
        m.fit(d.loc[tr, f], y[tr], sample_weight=w)
        p = m.predict_proba(d.loc[te, f])
        flag = p[:, 2] >= 0.3
        zero = d.loc[te, "zero_income"].to_numpy() == 1
        rows.append({"features": name,
                     "AUC extreme": roc_auc_score(y[te] == 2, p[:, 2]),
                     "recall extreme @0.3": recall_score(y[te] == 2, flag),
                     "recall $0-income @0.3": flag[zero].mean()})
    r = pd.DataFrame(rows)
    print(r.to_string(index=False, formatters={"AUC extreme": "{:.3f}".format,
                                               "recall extreme @0.3": "{:.1%}".format,
                                               "recall $0-income @0.3": "{:.1%}".format}))
    r.to_csv(OUT_DIR / "model_check_new_features.csv", index=False)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH, dtype={"geoid": str, "puma": str}, low_memory=False)
    df["geoid"] = df["geoid"].str.zfill(11)
    df["puma"] = df["puma"].str.zfill(5)
    df = household_features(df)
    household_summary(df)
    tracts = tract_table(df)
    model_check(df)

    df.to_csv(OUT_DIR / "households_enriched.csv.gz", index=False, compression="gzip")
    tracts.to_csv(OUT_DIR / "tract_enriched.csv")
    print(f"\nSaved households_enriched.csv.gz and tract_enriched.csv to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
