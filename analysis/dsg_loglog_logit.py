"""
Data for Social Good: improved logit, threshold tuning, log-log elasticities,
each run twice: ALL households vs DROPPING $0-income households.

Part 1  Logit fixes: dummy variables for income bracket and PUMA, log1p on dollar features.
        Compared against gradient boosting on the same inputs.
Part 2  Threshold table for "extremely short": recall / precision at cutoffs 0.2 to 0.5.
Part 3  Log-log regressions (coefficients = elasticities):
        3a household level, short households only:
           log(shortfall $) ~ log(income) + log(rent) + log(tract transport per adult)
                              + log1p(childcare) + household makeup
        3b tract level:
           log(share short) ~ log(rent) + log(transport per adult) + log(median income)
                              + log(childcare per child) + share of households with kids under 6
        OLS with robust (HC1) standard errors, plus VIF for multicollinearity.

How to run in PyCharm:  pip install pandas numpy scipy scikit-learn
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("san_diego_ca_hlb_hackathon_2024_20260811.csv")
OUT_DIR = Path("outputs")
SAMPLE_N = 300_000  # for the classification models; None = all rows
SEED = 42
CUTOFFS = [0.2, 0.3, 0.4, 0.5]

INCOME_ORDER = [
    "Less than $15,000", "$15,000 to $24,999", "$25,000 to $34,999",
    "$35,000 to $49,999", "$50,000 to $74,999", "$75,000 to $99,999",
    "$100,000 to $149,999", "$150,000 to $199,999", "$200,000 or more",
]
KIDS = ["no_teenager", "no_schooler", "no_preschooler", "no_toddler", "no_infant"]
HOUSEHOLD = ["no_adult"] + KIDS + ["hh_size"]


# ================================================================ data
def load():
    df = pd.read_csv(DATA_PATH, dtype={"geoid": str, "puma": str}, low_memory=False)
    df["geoid"] = df["geoid"].str.zfill(11)
    df["puma"] = df["puma"].str.zfill(5)
    df["gap_year"] = (df["hlb_year"] - df["hh_income"]).clip(lower=0)
    gap_pct = df["gap_year"] / df["hlb_year"]
    df["target"] = np.select([gap_pct > 0.5, gap_pct > 0], [2, 1], 0)
    df["transp_per_adult"] = df["transp_cost_month"] / df["no_adult"].clip(lower=1)
    # Tract location features: rent for a 2-person household (same bedroom count everywhere)
    rent2 = df[df["hh_size_recode"] == 2].groupby("geoid")["housing_cost_month"].median()
    df["tract_rent"] = df["geoid"].map(rent2)
    missing = df["tract_rent"].isna()
    if missing.any():  # tracts with no 2-person households: use the PUMA median
        df.loc[missing, "tract_rent"] = df.groupby("puma")["tract_rent"].transform("median")[missing]
        print(f"Rent filled from PUMA median for {df.loc[missing, 'geoid'].nunique()} tracts")
    df["tract_transp"] = df.groupby("geoid")["transp_per_adult"].transform("median")
    return df


def scenarios(df):
    return {
        "All households": df,
        "Dropping $0 income": df[df["hh_income"] > 0],
    }


# ================================================================ part 1 + 2
def logit_design(d):
    X = d[HOUSEHOLD].copy()
    X["log_tract_rent"] = np.log1p(d["tract_rent"])
    X["log_tract_transp"] = np.log1p(d["tract_transp"])
    inc = pd.Categorical(d["hh_income_cat"], INCOME_ORDER)
    X = X.join(pd.get_dummies(inc, prefix="inc", drop_first=True, dtype=float).set_index(d.index))
    X = X.join(pd.get_dummies(d["puma"], prefix="puma", drop_first=True, dtype=float))
    return X


def classification(df, label):
    d = df.sample(min(SAMPLE_N or len(df), len(df)), random_state=SEED)
    X_full = logit_design(d)
    inc_cols = [c for c in X_full if c.startswith("inc_")]
    sets = {"A: with income bracket": list(X_full.columns),
            "B: no income": [c for c in X_full if c not in inc_cols]}
    tr_idx, te_idx = train_test_split(d.index, test_size=0.25, stratify=d["target"], random_state=SEED)
    y_tr, y_te = d.loc[tr_idx, "target"], d.loc[te_idx, "target"]

    summary, thresh = [], []
    for sname, cols in sets.items():
        X_tr, X_te = X_full.loc[tr_idx, cols], X_full.loc[te_idx, cols]
        models = {
            "Logit (dummies + log)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, random_state=SEED),
        }
        for mname, m in models.items():
            m.fit(X_tr, y_tr)
            p = m.predict_proba(X_te)
            pred = p.argmax(axis=1)
            summary.append({
                "scenario": label, "features": sname, "model": mname,
                "accuracy": (pred == y_te).mean(),
                "AUC short": roc_auc_score(y_te > 0, p[:, 1] + p[:, 2]),
                "AUC extreme": roc_auc_score(y_te == 2, p[:, 2]),
                "recall extreme (default)": recall_score(y_te == 2, pred == 2),
            })
            for c in CUTOFFS:
                flag = p[:, 2] >= c
                thresh.append({
                    "scenario": label, "features": sname, "model": mname, "cutoff": c,
                    "flagged %": flag.mean(),
                    "recall": recall_score(y_te == 2, flag),
                    "precision": precision_score(y_te == 2, flag, zero_division=0),
                })
    return pd.DataFrame(summary), pd.DataFrame(thresh)


# ================================================================ part 3: OLS helpers
def ols(y, X, name):
    """OLS with HC1 robust standard errors. X: DataFrame without constant."""
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    yv = y.to_numpy(float)
    XtX_inv = np.linalg.inv(Xc.T @ Xc)
    beta = XtX_inv @ Xc.T @ yv
    resid = yv - Xc @ beta
    n, k = Xc.shape
    meat = Xc.T @ (Xc * resid[:, None] ** 2)
    cov = XtX_inv @ meat @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    r2 = 1 - (resid ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    out = pd.DataFrame({"coef": beta, "robust_se": se, "t": t, "p": p},
                       index=["const"] + list(X.columns))
    out["vif"] = [np.nan] + vif(X)
    print(f"\n{name}   n = {n:,}   R^2 = {r2:.3f}")
    print(out.to_string(formatters={"coef": "{:.3f}".format, "robust_se": "{:.3f}".format,
                                     "t": "{:.1f}".format, "p": "{:.3g}".format, "vif": "{:.1f}".format}))
    return out, r2


def vif(X):
    res = []
    for c in X.columns:
        others = X.drop(columns=c)
        A = np.column_stack([np.ones(len(X)), others.to_numpy(float)])
        b, *_ = np.linalg.lstsq(A, X[c].to_numpy(float), rcond=None)
        r = X[c].to_numpy(float) - A @ b
        r2 = 1 - (r ** 2).sum() / ((X[c] - X[c].mean()) ** 2).sum()
        res.append(1 / (1 - r2) if r2 < 1 else np.inf)
    return res


def loglog_household(df, label):
    d = df[(df["target"] > 0) & (df["hh_income"] > 0)]  # log needs positive income and gap
    X = pd.DataFrame({
        "log_income": np.log(d["hh_income"]),
        "log_rent": np.log(d["housing_cost_month"]),
        "log_transport_per_adult": np.log(d["tract_transp"]),
        "log1p_childcare": np.log1p(d["childcare_cost_month"]),
        # food and healthcare left out: they are set by household size/ages, so they
        # duplicate no_adult and n_kids (VIF 25 to 71, unstable signs)
        "no_adult": d["no_adult"],
        "n_kids": d[KIDS].sum(axis=1),
    })
    y = np.log(d["gap_year"])
    note = " (all short households have income > 0 in this model)" if label == "All households" else ""
    out, r2 = ols(y, X, f"3a Household log-log [{label}]{note}")
    return out.assign(model="3a household", scenario=label, r2=r2)


def loglog_tract(df, label):
    kids_cc = df[df["childcare_cost_month"] > 0]
    n_cc_kids = kids_cc[["no_schooler", "no_preschooler", "no_toddler", "no_infant"]].sum(axis=1).clip(lower=1)
    g = df.groupby("geoid")
    t = pd.DataFrame({
        "households": g.size(),
        "share_short": g["target"].apply(lambda s: (s > 0).mean()),
        "rent": g["tract_rent"].first(),
        "transport": g["tract_transp"].first(),
        "income": g["hh_income"].median(),
        "childcare_per_child": (kids_cc["childcare_cost_month"] / n_cc_kids).groupby(kids_cc["geoid"]).median(),
        "share_under6": g.apply(lambda x: (x[["no_preschooler", "no_toddler", "no_infant"]].sum(axis=1) > 0).mean()),
    })
    t = t[(t["households"] >= 100) & (t["share_short"] > 0)].dropna()
    X = pd.DataFrame({
        "log_rent": np.log(t["rent"]),
        "log_transport": np.log(t["transport"]),
        "log_median_income": np.log(t["income"]),
        "log_childcare_per_child": np.log(t["childcare_per_child"]),
        "share_under6": t["share_under6"],
    })
    out, r2 = ols(np.log(t["share_short"]), X, f"3b Tract log-log [{label}]  (tracts with 100+ households)")
    return out.assign(model="3b tract", scenario=label, r2=r2)


# ================================================================ main
def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = load()
    zero = (df["hh_income"] <= 0).sum()
    print(f"$0-income households: {zero:,} of {len(df):,} ({zero / len(df):.1%}); "
          f"{(df.loc[df['hh_income'] <= 0, 'target'] == 2).mean():.0%} of them are extremely short")

    all_sum, all_thr, all_ols = [], [], []
    for label, d in scenarios(df).items():
        print("\n" + "#" * 70 + f"\n# SCENARIO: {label}  ({len(d):,} households)\n" + "#" * 70)
        mix = d["target"].value_counts(normalize=True).sort_index()
        print("Target mix: not short {:.1%} | short {:.1%} | extremely short {:.1%}".format(*mix))
        s, th = classification(d, label)
        all_sum.append(s); all_thr.append(th)
        all_ols.append(loglog_household(d, label))
        all_ols.append(loglog_tract(d, label))

    summary = pd.concat(all_sum)
    thresh = pd.concat(all_thr)
    pct = "{:.1%}".format
    print("\n" + "=" * 70 + "\nPART 1: model comparison\n" + "=" * 70)
    print(summary.to_string(index=False, formatters={
        "accuracy": pct, "recall extreme (default)": pct,
        "AUC short": "{:.3f}".format, "AUC extreme": "{:.3f}".format}))
    print("\n" + "=" * 70 + "\nPART 2: thresholds for 'extremely short' (gradient boosting)\n" + "=" * 70)
    gb = thresh[thresh["model"] == "Gradient boosting"]
    print(gb.drop(columns="model").to_string(index=False, formatters={
        "flagged %": pct, "recall": pct, "precision": pct}))

    summary.to_csv(OUT_DIR / "logit_vs_gb_by_scenario.csv", index=False)
    thresh.to_csv(OUT_DIR / "threshold_table.csv", index=False)
    pd.concat(all_ols).to_csv(OUT_DIR / "loglog_elasticities.csv")
    print(f"\nSaved to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
