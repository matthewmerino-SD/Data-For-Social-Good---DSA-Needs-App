"""
Data for Social Good: shortfall model at every geographic level

Same 3-class target as dsg_shortfall_model.py:
  0 = not short, 1 = short (gap up to 50%), 2 = extremely short (gap over 50%)

For each geography level, location is described by that level's area stats:
  median rent, median transport cost per adult, and the area's share of short
  households (target encoding, computed on the TRAINING set only to avoid leakage).

Levels:
  County  : no location info (baseline)
  PUMA    : 22 areas, in the data
  SRA     : needs a tract-to-SRA file (SANDAG), see SRA_CROSSWALK
  ZIP     : needs the Census ZCTA-to-tract relationship file, see ZIP_CROSSWALK
  Tract   : 732 areas, in the data

Crosswalk downloads (optional; levels are skipped if the file is missing):
  ZIP: https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/tab20_zcta520_tract20_natl.txt
       Each tract is assigned to the ZIP it overlaps most by land area.
  SRA: any CSV with columns  geoid,sra  (11-digit tract GEOID, SRA name or code)

How to run in PyCharm:  pip install pandas scikit-learn
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("san_diego_ca_hlb_hackathon_2024_20260811.csv")
ZIP_CROSSWALK = Path("tab20_zcta520_tract20_natl.txt")
SRA_CROSSWALK = Path("tract_to_sra.csv")
OUT_DIR = Path("outputs")
SAMPLE_N = 300_000  # None = all rows
SEED = 42

INCOME_ORDER = [
    "Less than $15,000", "$15,000 to $24,999", "$25,000 to $34,999",
    "$35,000 to $49,999", "$50,000 to $74,999", "$75,000 to $99,999",
    "$100,000 to $149,999", "$150,000 to $199,999", "$200,000 or more",
]
HOUSEHOLD = ["no_adult", "no_teenager", "no_schooler", "no_preschooler",
             "no_toddler", "no_infant", "hh_size"]


def load():
    df = pd.read_csv(DATA_PATH, dtype={"geoid": str, "puma": str}, low_memory=False)
    df["geoid"] = df["geoid"].str.zfill(11)
    if SAMPLE_N:
        df = df.sample(SAMPLE_N, random_state=SEED)
    gap = ((df["hlb_year"] - df["hh_income"]) / df["hlb_year"]).clip(lower=0)
    df["target"] = np.select([gap > 0.5, gap > 0], [2, 1], 0)
    df["income_band"] = pd.Categorical(df["hh_income_cat"], INCOME_ORDER, ordered=True).codes
    df["transp_per_adult"] = df["transp_cost_month"] / df["no_adult"].clip(lower=1)
    df["county"] = "San Diego"
    return df


def attach_crosswalks(df):
    levels = {"County": "county", "PUMA": "puma"}
    if SRA_CROSSWALK.exists():
        sra = pd.read_csv(SRA_CROSSWALK, dtype=str)
        sra["geoid"] = sra["geoid"].str.zfill(11)
        df["sra"] = df["geoid"].map(sra.set_index("geoid")["sra"])
        levels["SRA"] = "sra"
    else:
        print(f"SRA skipped: {SRA_CROSSWALK} not found")
    if ZIP_CROSSWALK.exists():
        z = pd.read_csv(ZIP_CROSSWALK, sep="|", dtype=str,
                        usecols=["GEOID_ZCTA5_20", "GEOID_TRACT_20", "AREALAND_PART"])
        z = z[z["GEOID_TRACT_20"].str.startswith("06073")].dropna()
        z["AREALAND_PART"] = z["AREALAND_PART"].astype(float)
        best = z.sort_values("AREALAND_PART").drop_duplicates("GEOID_TRACT_20", keep="last")
        df["zip"] = df["geoid"].map(best.set_index("GEOID_TRACT_20")["GEOID_ZCTA5_20"])
        levels["ZIP"] = "zip"
    else:
        print(f"ZIP skipped: {ZIP_CROSSWALK} not found")
    levels["Tract"] = "geoid"
    return df, levels


def area_features(train, test, col):
    """Area stats from the training set, mapped onto both sets."""
    if col == "county":
        return train.assign(), test.assign(), []
    stats = train.groupby(col).agg(
        area_rent=("housing_cost_month", "median"),
        area_transp=("transp_per_adult", "median"),
        area_short_rate=("target", lambda s: (s > 0).mean()),
        area_extreme_rate=("target", lambda s: (s == 2).mean()),
    )
    feats = list(stats.columns)
    tr = train.join(stats, on=col)
    te = test.join(stats, on=col)
    te[feats] = te[feats].fillna(stats.median())  # unseen areas
    return tr, te, feats


def fit_eval(X_tr, y_tr, X_te, y_te):
    out = {}
    models = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "GradBoost": HistGradientBoostingClassifier(max_iter=300, random_state=SEED),
    }
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)
        pred = m.predict(X_te)
        out[name] = {
            "accuracy": (pred == y_te).mean(),
            "AUC short": roc_auc_score(y_te > 0, p[:, 1] + p[:, 2]),
            "AUC extreme": roc_auc_score(y_te == 2, p[:, 2]),
            "recall extreme": recall_score(y_te == 2, pred == 2),
        }
    return out


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df, levels = attach_crosswalks(load())
    train, test = train_test_split(df, test_size=0.25, stratify=df["target"], random_state=SEED)

    rows = []
    for level, col in levels.items():
        n_areas = df[col].nunique()
        tr, te, loc = area_features(train, test, col)
        for scenario, base in {"A: with income bracket": HOUSEHOLD + ["income_band"],
                               "B: no income": HOUSEHOLD}.items():
            feats = base + loc
            res = fit_eval(tr[feats], tr["target"], te[feats], te["target"])
            for model, r in res.items():
                rows.append({"level": level, "areas": n_areas, "scenario": scenario, "model": model, **r})
            print(f"done: {level:<6} {scenario:<24} areas={n_areas}")

        # How varied is need across areas at this level?
        if col != "county":
            rate = df.groupby(col)["target"].apply(lambda s: (s > 0).mean())
            print(f"   share short across {level} areas: min {rate.min():.0%}  "
                  f"median {rate.median():.0%}  max {rate.max():.0%}")

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "model_by_geography.csv", index=False)
    fmt = {c: "{:.3f}".format for c in ["AUC short", "AUC extreme"]}
    fmt.update({c: "{:.1%}".format for c in ["accuracy", "recall extreme"]})
    for scen in res["scenario"].unique():
        print(f"\n=== Scenario {scen} ===")
        print(res[res["scenario"] == scen].drop(columns="scenario").to_string(index=False, formatters=fmt))


if __name__ == "__main__":
    main()
