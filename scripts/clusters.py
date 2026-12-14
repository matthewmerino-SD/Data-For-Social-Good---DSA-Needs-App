"""
Neighborhood types: k-means clustering of census tracts on their need and cost profile.

  python scripts/clusters.py

Needs scikit-learn. Reads data/processed/tract_metrics.csv and writes
data/processed/tract_clusters.csv (tract id -> type) and data/processed/clusters.json (type profiles),
which the Insights page reads. Types are named by rules on their averages, so names don't depend on
k-means' arbitrary label order.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import PROCESSED, puma_short_name  # noqa: E402

K = 5
FEATURES = {
    "pct_short": "Households below budget", "pct_hidden": "Hidden need (above 225% FPL)",
    "pct_extreme": "More than 50% short", "median_income": "Median household income",
    "cost_index": "Cost of living (county = 100)", "share_housing": "Housing share of budget",
    "share_childcare": "Childcare share of budget", "share_transp": "Transportation share of budget",
    "pct_with_kids_under6": "Households with a child under 6",
    "pct_housing_burden50": "Rent over half of income",
}
TYPES = {
    "deep": ("Deep need", "#b2182b",
             "Most households fall short, many by more than half, on the lowest incomes in the county.",
             "Cash aid, food and housing help, and enrollment in poverty programs most of them qualify for."),
    "family": ("Working families, hidden need", "#ef8a62",
               "Families with young children on middle incomes: the highest hidden need, missed by poverty cutoffs.",
               "Childcare subsidies, tax-credit help and programs whose income limits reach up to the living budget."),
    "urban": ("Urban renters", "#7b4fb3",
              "Mostly adults without young children in central San Diego, where rent takes the biggest share.",
              "Rental assistance, eviction prevention and housing navigation."),
    "car": ("Car-dependent suburbs and rural", "#2c7fb8",
            "Outer suburbs and back country where transportation takes the largest share of the budget.",
            "Transit passes, gas and car-repair aid, and services brought to residents (mobile clinics, pantries)."),
    "coastal": ("High-cost, higher-income", "#9e9e9e",
                "The highest incomes and costs; the lowest share short, but hidden need still appears in pockets.",
                "Targeted outreach to the families who are short, rather than area-wide programs."),
}


def name_clusters(prof):
    """Map k-means labels to type keys using simple, explainable rules."""
    left = list(prof.index)
    names = {}
    for key, col, how in [("deep", "pct_short", "max"), ("coastal", "median_income", "max"),
                          ("urban", "share_housing", "max"), ("car", "share_transp", "max")]:
        p = prof.loc[left, col]
        c = p.idxmax() if how == "max" else p.idxmin()
        names[c] = key
        left.remove(c)
    names[left[0]] = "family"
    return names


def main():
    t = pd.read_csv(PROCESSED / "tract_metrics.csv", dtype={"id": str, "puma": str})
    t = t[t["reliable"]].copy()
    X = t[list(FEATURES)].copy()
    X["median_income"] = np.log(X["median_income"])
    Z = StandardScaler().fit_transform(X)

    km = KMeans(K, n_init=50, random_state=0).fit(Z)
    t["c"] = km.labels_
    sil = float(silhouette_score(Z, km.labels_))
    # stability: rerun with other random starts and on 80% subsamples, compare with the main solution
    rng = np.random.default_rng(1)
    aris = []
    for s in range(10):
        idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        lab = KMeans(K, n_init=10, random_state=100 + s).fit(Z[idx]).labels_
        aris.append(adjusted_rand_score(km.labels_[idx], lab))
    scores = {k: float(silhouette_score(Z, KMeans(k, n_init=20, random_state=0).fit(Z).labels_)) for k in range(3, 8)}

    prof = t.groupby("c")[list(FEATURES)].mean()
    names = name_clusters(prof)
    t["type"] = t["c"].map(names)
    t["short_hh"] = t["pct_short"] * t["households"]
    t["hidden_hh"] = t["pct_hidden"] * t["households"]
    county = t[list(FEATURES)].mean()

    types = []
    for key in ["deep", "family", "urban", "car", "coastal"]:
        g = t[t["type"] == key]
        label, color, desc, help_ = TYPES[key]
        means = g[list(FEATURES)].mean()
        types.append({
            "key": key, "name": label, "color": color, "description": desc, "help": help_,
            "tracts": int(len(g)), "households": int(g["households"].sum()),
            "short_households": int(g["short_hh"].sum()), "hidden_households": int(g["hidden_hh"].sum()),
            "profile": {f: float(means[f]) for f in FEATURES},
            "top_areas": [puma_short_name(p) for p in g["puma"].value_counts().head(3).index],
        })
    out = {"k": K, "silhouette": sil, "silhouette_by_k": scores, "stability_ari": float(np.mean(aris)),
           "features": FEATURES, "county": {f: float(county[f]) for f in FEATURES}, "types": types,
           "tracts": int(len(t))}
    t[["id", "type"]].to_csv(PROCESSED / "tract_clusters.csv", index=False)
    (PROCESSED / "clusters.json").write_text(json.dumps(out, indent=1))
    for ty in types:
        print(f"{ty['name']:34s} {ty['tracts']:4d} tracts  short {ty['profile']['pct_short']:.0%}  "
              f"hidden {ty['profile']['pct_hidden']:.0%}  income ${ty['profile']['median_income']:,.0f}")
    print(f"silhouette {sil:.2f}, stability (adjusted Rand) {np.mean(aris):.2f}")


if __name__ == "__main__":
    main()
