"""
Build the small, app-ready tables from the raw HLB household file.

  python scripts/build_data.py                      # raw CSV in data/raw/
  python scripts/build_data.py --raw path/to.csv    # raw CSV elsewhere

Writes to data/processed/:
  county_summary.json   headline numbers
  puma_metrics.csv      one row per PUMA, every metric in src/config.py
  tract_metrics.csv     one row per tract (+ PUMA, reliability flag, shrunk rate)
  tiers.csv             households per need tier, per area
  hh_types.csv          household types: counts, short, hidden need, per area
  aid_grid.csv          aid what-if results per component x coverage x area

These files are small enough to commit to GitHub; the raw CSV (175 MB) is not.
If data/external/tract_enriched_with_hpi.csv exists (from analysis/dsg_hpi_merge.py),
HPI percentiles are added.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (COMPONENTS, COUNTY_ID, HPI_FILE, MIN_RELIABLE_HH,  # noqa: E402
                        PROCESSED, RAW_CSV)
from src.metrics import area_metrics, derive, tier_table as _tier_table  # noqa: E402
KIDS = ["no_teenager", "no_schooler", "no_preschooler", "no_toddler", "no_infant"]
UNDER6 = ["no_preschooler", "no_toddler", "no_infant"]
COVERAGES = [0.25, 0.5, 0.75, 1.0]


# ================================================================ household prep
def prepare(path):
    df = pd.read_csv(path, dtype={"geoid": str, "puma": str}, low_memory=False)
    df["geoid"] = df["geoid"].str.zfill(11)
    df["puma"] = df["puma"].str.zfill(5)
    df["county"] = COUNTY_ID
    n_kids = df[KIDS].sum(axis=1)
    df["n_kids"] = n_kids
    df["has_under6"] = (df[UNDER6].sum(axis=1) > 0).astype(int)
    df = derive(df)  # shared rules in src/metrics.py
    df["hh_type"] = np.select(
        [df["no_adult"] == 0, (df["no_adult"] == 1) & (n_kids == 0), n_kids == 0, df["no_adult"] == 1],
        ["No adult 19+", "Single adult, no kids", "2+ adults, no kids", "Single parent"],
        "2+ adults with kids")
    return df


def save_households(df):
    """Compact household file (about 7 MB) so the app can recalculate metrics for any
    income segment. Only the columns the metrics need; no IDs beyond the tract."""
    g = pd.Categorical(df["geoid"])
    arr = dict(geoid_codes=g.codes.astype("int16"), geoid_cats=np.array(g.categories, dtype="<U11"),
               hh_size=df["hh_size"].to_numpy("int8"), no_adult=df["no_adult"].to_numpy("int8"),
               n_kids=df["n_kids"].to_numpy("int8"), has_under6=df["has_under6"].to_numpy("int8"),
               hh_income=df["hh_income"].to_numpy("float32"), hlb_year=df["hlb_year"].to_numpy("float32"),
               hlb_no_tax_year=df["hlb_no_tax_year"].to_numpy("float32"))
    for stem, _ in COMPONENTS:
        arr[f"{stem}_cost_month"] = df[f"{stem}_cost_month"].to_numpy("float32")
    np.savez_compressed(PROCESSED / "households.npz", **arr)


def cost_index_by_tract(df):
    """Pre-tax monthly budget for 2 adults + 2 kids in every tract."""
    ref = df[(df["no_adult"] == 2) & (df["n_kids"] == 2)]
    food = ref["food_cost_month"].median()
    health = ref["healthcare_cost_month"].median()
    childcare = ref["childcare_cost_month"].median()
    tract_puma = df.groupby("geoid")["puma"].first()
    rent4 = df[df["hh_size_recode"] == 4].groupby("geoid")["housing_cost_month"].median()
    rent4 = rent4.reindex(tract_puma.index)
    rent4 = rent4.fillna(tract_puma.map(rent4.groupby(tract_puma).median()))
    transp = (df["transp_cost_month"] / df["no_adult"].clip(lower=1)).groupby(df["geoid"]).median() * 2
    bband = df.groupby("geoid")["broadband_cost_month"].median()
    total = rent4 + transp + bband + food + health + childcare + 0.2 * (food + rent4)
    return total / total.median() * 100


def shrink_rate(k, n, group):
    """Empirical Bayes shrinkage of tract rates toward their PUMA rate (stabilises tiny tracts)."""
    p = k / n
    prior = (k.groupby(group).sum() / n.groupby(group).sum()).reindex(group.values).to_numpy()
    tau2 = max(np.var(p - prior) - np.mean(prior * (1 - prior) / n), 1e-6)
    m = np.mean(prior * (1 - prior)) / tau2
    return (k + m * prior) / (n + m)


def add_hpi(tracts):
    """Healthy Places Index 3.0 from the HPI API (2020 census tracts).
    Expects columns geoid, value (HPI score) and percentile (0-1, statewide; higher = healthier)."""
    if not HPI_FILE.exists():
        print(f"(no HPI file at {HPI_FILE}; skipping HPI)")
        return tracts
    h = pd.read_csv(HPI_FILE, dtype={"geoid": str})
    h["geoid"] = h["geoid"].str.zfill(11)
    h = h[h["geoid"].str.startswith(COUNTY_ID)].set_index("geoid")
    pct = h["percentile"] * (100 if h["percentile"].max() <= 1.0 else 1)
    out = tracts.join(pct.rename("hpi_pctile")).join(h["value"].rename("hpi_score"))
    print(f"HPI: matched {out['hpi_pctile'].notna().sum()} of {len(out)} tracts")
    return out


# ================================================================ other tables
def tier_table(df):
    return _tier_table(df, [("county", "county"), ("puma", "puma"), ("tract", "geoid")])


def hh_type_table(df):
    rows = []
    for level, key in [("county", "county"), ("puma", "puma")]:
        t = df.groupby([key, "hh_type"]).agg(
            households=("short", "size"), short=("short", "sum"), hidden_need=("hidden_need", "sum"),
            extreme=("extreme", "sum"), median_income=("hh_income", "median"),
            median_budget=("hlb_year", "median")).reset_index()
        t = t.rename(columns={key: "id"})
        t.insert(0, "level", level)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def status(required, income):
    gap = ((required - income) / required).clip(lower=0)
    return np.select([gap > 0.5, gap > 0], [2, 1], 0)


def aid_grid(df):
    base = status(df["hlb_year"], df["hh_income"])
    short = base > 0
    gross_up = df["hlb_year"] / df["hlb_no_tax_year"]
    rows = []
    for stem, label in COMPONENTS:
        for cov in COVERAGES:
            aid = np.where(short, df[f"{stem}_cost_month"] * 12 * cov, 0.0)
            new = status(df["hlb_year"] - aid * gross_up, df["hh_income"])
            tmp = pd.DataFrame({
                "puma": df["puma"], "aid": aid,
                "ext_to_short": (base == 2) & (new == 1),
                "ext_to_covered": (base == 2) & (new == 0),
                "short_to_covered": (base == 1) & (new == 0),
                "extreme_before": base == 2, "short_before": base == 1,
            })
            for level, grp in [("county", pd.Series(COUNTY_ID, index=df.index)), ("puma", tmp["puma"])]:
                s = tmp.drop(columns="puma").groupby(grp).sum()
                s["level"], s["component"], s["coverage"] = level, label, cov
                rows.append(s.reset_index(names="id"))
    out = pd.concat(rows, ignore_index=True)
    out["cost_musd"] = out.pop("aid") / 1e6
    moved = out["ext_to_short"] + out["ext_to_covered"] + out["short_to_covered"]
    out["moved_up"] = moved
    out["moved_per_musd"] = moved / out["cost_musd"].where(out["cost_musd"] > 0)
    return out


def county_summary(df, county_row):
    shares = {label: float(county_row[f"share_{stem}"]) for stem, label in COMPONENTS}
    return {
        "households": int(len(df)),
        "people": int(df["hh_size"].sum()),
        "tracts": int(df["geoid"].nunique()),
        "pumas": int(df["puma"].nunique()),
        "short_households": int(df["short"].sum()),
        "short_people": int(df["short_people"].sum()),
        "pct_short": float(df["short"].mean()),
        "pct_short_people": float(df["short_people"].sum() / df["hh_size"].sum()),
        "below_225fpl_people": int(df.loc[df["below_225"] == 1, "hh_size"].sum()),
        "hidden_households": int(df["hidden_need"].sum()),
        "hidden_people": int(df.loc[df["hidden_need"] == 1, "hh_size"].sum()),
        "extreme_households": int(df["extreme"].sum()),
        "crisis_households": int(df["zero_income"].sum()),
        "near_miss_households": int(df["near_miss"].sum()),
        "total_gap_billion": float(df["gap_year"].sum() / 1e9),
        "median_gap": float(df.loc[df["short"] == 1, "gap_year"].median()),
        "budget_shares": shares,
        "poverty_measure": "2024 HHS poverty guidelines ($15,060 + $5,380 per extra person)",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW_CSV)
    args = ap.parse_args()
    if not args.raw.exists():
        sys.exit(f"Raw CSV not found: {args.raw}\nPut it in data/raw/ or pass --raw path/to/file.csv")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    print("Loading households...")
    df = prepare(args.raw)

    county = area_metrics(df, "county")
    pumas = area_metrics(df, "puma")
    tracts = area_metrics(df, "geoid")
    tracts.insert(0, "puma", df.groupby("geoid")["puma"].first())
    tracts["reliable"] = tracts["households"] >= MIN_RELIABLE_HH
    short_k = df.groupby("geoid")["short"].sum()
    tracts["pct_short_shrunk"] = shrink_rate(short_k, tracts["households"], tracts["puma"])

    tracts["cost_index"] = cost_index_by_tract(df)
    w = tracts["households"]
    pumas["cost_index"] = (tracts["cost_index"] * w).groupby(tracts["puma"]).sum() / w.groupby(tracts["puma"]).sum()
    county["cost_index"] = 100.0

    tracts = add_hpi(tracts)
    if "hpi_pctile" in tracts:
        ok = tracts["hpi_pctile"].notna()
        tw = tracts.loc[ok]
        pumas["hpi_pctile"] = (tw["hpi_pctile"] * tw["households"]).groupby(tw["puma"]).sum() / \
            tw["households"].groupby(tw["puma"]).sum()

    pumas.to_csv(PROCESSED / "puma_metrics.csv")
    tracts.to_csv(PROCESSED / "tract_metrics.csv")
    county.to_csv(PROCESSED / "county_metrics.csv")
    tier_table(df).to_csv(PROCESSED / "tiers.csv", index=False)
    save_households(df)
    hh_type_table(df).to_csv(PROCESSED / "hh_types.csv", index=False)
    print("Running aid simulations...")
    aid_grid(df).to_csv(PROCESSED / "aid_grid.csv", index=False)
    with open(PROCESSED / "county_summary.json", "w") as f:
        json.dump(county_summary(df, county.iloc[0]), f, indent=2)

    size = sum(p.stat().st_size for p in PROCESSED.iterdir()) / 1e6
    print(f"Done: {len(pumas)} PUMAs, {len(tracts)} tracts -> {PROCESSED} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
