"""
Data for Social Good: Needs Assessment Tool, initial analysis
USD MSBA x Data Science Alliance, Fall 2026

What it does
  0. Loads the HLB synthetic population and runs validation checks
  1. Who is missed: households short of the living budget but above poverty cutoffs
  3. What drives the gap: cost component shares by tract
  4. How deep is the need: shortfall depth buckets
  5. Geography: how much need hides inside coarser areas (tract vs PUMA)
  (Question 2 needs HPI data; a join stub is at the bottom.)

How to run in PyCharm
  pip install pandas matplotlib
  Set DATA_PATH below, then Run. Results print to the console and save to ./outputs
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
DATA_PATH = Path("san_diego_ca_hlb_hackathon_2024_20260811.csv")
OUT_DIR = Path("outputs")
MIN_TRACT_HH = 100  # tracts with fewer households are flagged as unreliable

# 2024 HHS poverty guidelines (48 contiguous states)
FPL_BASE, FPL_PER_EXTRA = 15_060, 5_380
FPL_CUTOFFS = [1.00, 2.00, 2.25]

COST_COLS = {
    "housing_cost_month": "Housing",
    "childcare_cost_month": "Childcare",
    "transp_cost_month": "Transportation",
    "healthcare_cost_month": "Healthcare",
    "food_cost_month": "Food",
    "broadband_cost_month": "Broadband",
    "other_cost_month": "Other",
}
KID_COLS = ["no_teenager", "no_schooler", "no_preschooler", "no_toddler", "no_infant"]
UNDER6_COLS = ["no_preschooler", "no_toddler", "no_infant"]

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", "{:,.2f}".format)


def header(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------- load
def load(path):
    df = pd.read_csv(path, dtype={"geoid": str, "puma": str}, low_memory=False)
    df["geoid"] = df["geoid"].str.zfill(11)
    df["puma"] = df["puma"].str.zfill(5)
    return df


# ---------------------------------------------------------------- 0. validation
def validate(df):
    header("0. DATA VALIDATION")
    checks = {
        "rows": len(df),
        "tracts": df["geoid"].nunique(),
        "PUMAs": df["puma"].nunique(),
        "duplicate household ids": df["synpop_hh_id"].duplicated().sum(),
        "missing values (all columns)": int(df.isna().sum().sum()),
        "hh_size != sum of age bands": int(
            (df["hh_size"] != df[["no_adult"] + KID_COLS].sum(axis=1)).sum()
        ),
        "hlb_no_tax != 12 x components (>$1 off)": int(
            ((df[list(COST_COLS)].sum(axis=1) * 12 - df["hlb_no_tax_year"]).abs() > 1).sum()
        ),
        "hlb_year != no_tax + taxes (>$1 off)": int(
            ((df["hlb_no_tax_year"] + df["hlb_taxes_year"] - df["hlb_year"]).abs() > 1).sum()
        ),
        "vulnerable flag mismatch": int(
            ((df["hh_income"] < df["hlb_year"]).astype(int) != df["economically_vulnerable"]).sum()
        ),
        "households with $0 income": int((df["hh_income"] <= 0).sum()),
        "households with no adult (19+)": int((df["no_adult"] == 0).sum()),
    }
    for k, v in checks.items():
        print(f"  {k:<45}{v:>12,}")

    people = df["hh_size"].sum()
    vuln_people = df.loc[df["economically_vulnerable"] == 1, "hh_size"].sum()
    print(f"\n  People in county:                 {people:>12,}")
    print(f"  People below living budget:       {vuln_people:>12,}  ({vuln_people / people:.1%})")
    print(f"  Households below living budget:   {df['economically_vulnerable'].sum():>12,}"
          f"  ({df['economically_vulnerable'].mean():.1%})")


# ---------------------------------------------------------------- features
def add_features(df):
    df["n_kids"] = df[KID_COLS].sum(axis=1)
    df["has_under6"] = df[UNDER6_COLS].sum(axis=1) > 0

    def hh_type(r):
        if r.no_adult == 0:
            return "No adult 19+"
        if r.n_kids == 0:
            return "1 adult, no kids" if r.no_adult == 1 else "2+ adults, no kids"
        return "1 adult with kids" if r.no_adult == 1 else "2+ adults with kids"

    df["hh_type"] = [hh_type(r) for r in df[["no_adult", "n_kids"]].itertuples()]

    df["fpl"] = FPL_BASE + FPL_PER_EXTRA * (df["hh_size"] - 1)
    df["income_pct_fpl"] = df["hh_income"] / df["fpl"]
    df["vuln"] = df["economically_vulnerable"] == 1

    # Shortfall: gross income needed minus gross income (like-for-like per dictionary)
    df["gap_year"] = (df["hlb_year"] - df["hh_income"]).clip(lower=0)
    df["gap_pct"] = df["gap_year"] / df["hlb_year"]
    df["depth"] = pd.cut(
        df["gap_pct"],
        bins=[-np.inf, 0, 0.10, 0.25, 0.50, np.inf],
        labels=["Not short", "Slightly (<10%)", "Moderately (10-25%)",
                "Substantially (25-50%)", "Severely (>50%)"],
    )
    return df


# ---------------------------------------------------------------- 1. who is missed
def who_is_missed(df):
    header("1. WHO IS MISSED")
    rows = []
    for c in FPL_CUTOFFS:
        below = df["income_pct_fpl"] < c
        missed = df["vuln"] & ~below
        rows.append({
            "poverty cutoff": f"{c:.0%} FPL",
            "people below cutoff": df.loc[below, "hh_size"].sum(),
            "people below budget": df.loc[df["vuln"], "hh_size"].sum(),
            "MISSED people": df.loc[missed, "hh_size"].sum(),
            "MISSED households": int(missed.sum()),
        })
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT_DIR / "q1_missed_by_cutoff.csv", index=False)

    # Missed group = short of budget but at or above 225% FPL
    df["missed_225"] = df["vuln"] & (df["income_pct_fpl"] >= 2.25)
    by_type = df.groupby("hh_type").agg(
        households=("synpop_hh_id", "size"),
        missed_hh=("missed_225", "sum"),
        median_income=("hh_income", "median"),
        median_budget=("hlb_year", "median"),
    )
    by_type["missed_rate"] = by_type["missed_hh"] / by_type["households"]
    by_type["share_of_all_missed"] = by_type["missed_hh"] / by_type["missed_hh"].sum()
    by_type = by_type.sort_values("missed_hh", ascending=False)
    print("\nMissed households (short of budget, above 225% FPL) by household type:")
    print(by_type.to_string())
    by_type.to_csv(OUT_DIR / "q1_missed_by_hh_type.csv")

    u6 = df.groupby("has_under6")["missed_225"].mean()
    print(f"\nMissed rate with kids under 6: {u6.get(True, 0):.1%}   without: {u6.get(False, 0):.1%}")


# ---------------------------------------------------------------- tract table
def build_tract_table(df):
    g = df.groupby("geoid")
    t = pd.DataFrame({
        "puma": g["puma"].first(),
        "households": g.size(),
        "people": g["hh_size"].sum(),
        "vuln_share": g["vuln"].mean(),
        "missed_225_share": g["missed_225"].mean(),
        "below_225fpl_share": g["income_pct_fpl"].apply(lambda s: (s < 2.25).mean()),
        "median_gap_vuln": df[df["vuln"]].groupby("geoid")["gap_year"].median(),
        "total_gap_musd": g["gap_year"].sum() / 1e6,
        "severe_share_of_vuln": df[df["vuln"]].groupby("geoid")["gap_pct"].apply(lambda s: (s > 0.5).mean()),
    })
    t["reliable"] = t["households"] >= MIN_TRACT_HH
    return t


# ---------------------------------------------------------------- 3. drivers
def cost_drivers(df, tracts):
    header("3. WHAT DRIVES THE GAP")
    v = df[df["vuln"]]
    shares = v[list(COST_COLS)].sum().div(v["hlb_no_tax_year"].sum() / 12).rename(COST_COLS)
    print("County: share of the pre-tax budget, households below budget:")
    print(shares.sort_values(ascending=False).map("{:.1%}".format).to_string())

    # Tract driver: which component is most above its county average share
    tract_sum = v.groupby("geoid")[list(COST_COLS)].sum().rename(columns=COST_COLS)
    tract_share = tract_sum.div(tract_sum.sum(axis=1), axis=0)
    excess = tract_share - shares
    main = ["Housing", "Childcare", "Transportation", "Healthcare"]
    tracts["top_driver"] = excess[main].idxmax(axis=1)
    for c in main:
        tracts[f"share_{c.lower()}"] = tract_share[c]
    print("\nTracts by standout driver (component most above county average):")
    print(tracts.loc[tracts["reliable"], "top_driver"].value_counts().to_string())


# ---------------------------------------------------------------- 4. depth
def depth(df, tracts):
    header("4. HOW DEEP IS THE NEED")
    d = df.groupby("depth", observed=False).agg(households=("synpop_hh_id", "size"),
                                                 people=("hh_size", "sum"))
    d["share_hh"] = d["households"] / d["households"].sum()
    print(d.to_string())
    d.to_csv(OUT_DIR / "q4_depth.csv")

    v = df[df["vuln"]]
    print(f"\nTotal annual shortfall: ${v['gap_year'].sum() / 1e9:,.1f}B   "
          f"median per short household: ${v['gap_year'].median():,.0f}")
    zero = v["hh_income"] <= 0
    print(f"  excluding $0-income households: median ${v.loc[~zero, 'gap_year'].median():,.0f}")

    r = tracts[tracts["reliable"]]
    wide = (r["vuln_share"] > r["vuln_share"].median()) & (r["severe_share_of_vuln"] < r["severe_share_of_vuln"].median())
    deep = (r["severe_share_of_vuln"] > r["severe_share_of_vuln"].quantile(0.75))
    print(f"\nReliable tracts with wide but shallow need (cash aid candidates): {wide.sum()}")
    print(f"Reliable tracts with deep need, top quartile severe (intensive services): {deep.sum()}")


# ---------------------------------------------------------------- 5. geography
def geography(tracts):
    header("5. DOES GEOGRAPHY CHANGE THE STORY (tract vs PUMA)")
    r = tracts[tracts["reliable"]].copy()
    puma_rate = r.groupby("puma").apply(lambda x: np.average(x["vuln_share"], weights=x["households"]))
    r["puma_vuln_share"] = r["puma"].map(puma_rate)
    r["tract_rank_pct"] = r["vuln_share"].rank(pct=True)
    r["puma_rank_pct"] = r["puma_vuln_share"].rank(pct=True)

    top_tract = r["tract_rank_pct"] >= 0.9
    hidden = top_tract & (r["puma_rank_pct"] < 0.5)
    print(f"Top-10% need tracts: {top_tract.sum()}")
    print(f"  ...that sit in a below-median-need PUMA (hidden by averaging): {hidden.sum()}")
    print(f"Rank correlation tract vs its PUMA: {r['tract_rank_pct'].corr(r['puma_rank_pct'], method='spearman'):.2f}")

    spread = r.groupby("puma")["vuln_share"].agg(["min", "max", "count"])
    spread["range"] = spread["max"] - spread["min"]
    print("\nPUMAs with the widest spread of need across their tracts:")
    print(spread.sort_values("range", ascending=False).head(5).to_string())
    r.loc[hidden].sort_values("vuln_share", ascending=False).to_csv(OUT_DIR / "q5_hidden_tracts.csv")


# ---------------------------------------------------------------- charts
def charts(df, tracts):
    by = df[df["missed_225"]].groupby("hh_type").size().sort_values()
    by.plot.barh(title="Missed households by type\n(short of budget, above 225% FPL)")
    plt.xlabel("Households"); plt.tight_layout(); plt.savefig(OUT_DIR / "chart_missed_by_type.png", dpi=150); plt.close()

    d = df.groupby("depth", observed=False).size()
    d.plot.bar(title="Households by depth of shortfall", rot=20)
    plt.ylabel("Households"); plt.tight_layout(); plt.savefig(OUT_DIR / "chart_depth.png", dpi=150); plt.close()

    r = tracts[tracts["reliable"]]
    plt.scatter(r["below_225fpl_share"], r["vuln_share"], s=8, alpha=0.5)
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("Share below 225% FPL"); plt.ylabel("Share below living budget")
    plt.title("Each dot is a tract: distance above the line is hidden need")
    plt.tight_layout(); plt.savefig(OUT_DIR / "chart_hidden_need_scatter.png", dpi=150); plt.close()


# ---------------------------------------------------------------- 2. HPI stub
def join_hpi(tracts, hpi_path=None):
    """Question 2. Download HPI 3.0 tract scores, then set hpi_path.
    Expects columns: geoid (11-digit) and hpi_pctile (0-100)."""
    if hpi_path is None:
        return tracts
    hpi = pd.read_csv(hpi_path, dtype={"geoid": str})
    t = tracts.join(hpi.set_index("geoid")[["hpi_pctile"]], how="left")
    t["hidden_need_flag"] = (t["hpi_pctile"] >= 60) & (t["vuln_share"] >= t["vuln_share"].quantile(0.75))
    print(f"\nTracts that look healthy on HPI but have top-quartile need: {t['hidden_need_flag'].sum()}")
    return t


# ---------------------------------------------------------------- main
def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = load(DATA_PATH)
    validate(df)
    df = add_features(df)
    who_is_missed(df)
    tracts = build_tract_table(df)
    print(f"\nTracts below {MIN_TRACT_HH} households (flagged unreliable): {(~tracts['reliable']).sum()}")
    cost_drivers(df, tracts)
    depth(df, tracts)
    geography(tracts)
    tracts = join_hpi(tracts)
    tracts.to_csv(OUT_DIR / "tract_summary.csv")
    charts(df, tracts)
    print(f"\nDone. Files saved to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
