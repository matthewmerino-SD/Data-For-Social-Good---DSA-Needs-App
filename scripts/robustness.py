"""
Robustness check for the key takeaway "each school-age child raises the odds of being missed".

  python scripts/robustness.py [path to HLB csv]

Needs scikit-learn (pip install scikit-learn). Writes data/processed/robustness.json, which the
Insights page reads. "Missed" = income below the household's living budget but at or above 225% FPL.
The child variable is children aged 4 to 11 (no_preschooler 4-5 + no_schooler 6-11, per the data dictionary).

Checks:
  1. Baseline logistic regression (household makeup + region), as in the team's fact-check
  2. Same model at different income levels (bands of income relative to the poverty line)
  3. Same model in each region (PUMA) and for each number of adults
  4. Alternative specifications (no region, add income, add tract cost level)
  5. Bootstrap 95% interval for the odds ratio
  6. Machine learning: gradient boosting on the same inputs, with the counterfactual effect of one more child
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import PROCESSED, PUMA_NAMES, RAW_CSV, puma_short_name  # noqa: E402

KID = "kids_4_11"
OTHER = ["no_adult", "no_teenager", "no_toddler", "no_infant"]
RNG = np.random.default_rng(7)


def load(path):
    cols = ["geoid", "puma", "no_adult", "no_teenager", "no_schooler", "no_preschooler", "no_toddler", "no_infant",
            "hh_size", "hh_income", "hlb_year", "housing_cost_month"]
    df = pd.read_csv(path, usecols=cols, dtype={"geoid": str, "puma": str})
    df = df[df["no_adult"] > 0].copy()  # the 235 households with no adult have no transportation cost
    df[KID] = df["no_preschooler"] + df["no_schooler"]
    df["fpl"] = 15060 + 5380 * (df["hh_size"] - 1)
    df["fpl_ratio"] = df["hh_income"] / df["fpl"]
    df["missed"] = ((df["hh_income"] < df["hlb_year"]) & (df["fpl_ratio"] >= 2.25)).astype(int)
    # tract cost level: median 2-adult rent in the tract, relative to the county
    df["log_income"] = np.log1p(df["hh_income"].clip(lower=0))
    rent = df.groupby("geoid")["housing_cost_month"].median()
    df["tract_rent_index"] = df["geoid"].map(rent / rent.median())
    return df


def design(d, region=True, extra=()):
    X = d[[KID] + OTHER + list(extra)].astype(float)
    if region:
        X = X.join(pd.get_dummies(d["puma"], prefix="p", drop_first=True, dtype=float))
    return X


def odds_ratio(d, region=True, extra=(), min_events=200):
    """Odds ratio for one more child aged 4-11, from an unpenalized logistic regression."""
    y = d["missed"]
    if y.sum() < min_events or (1 - y).sum() < min_events or d[KID].nunique() < 2:
        return None
    X = design(d, region, extra)
    X = X.loc[:, X.std() > 0]
    m = LogisticRegression(penalty=None, max_iter=2000, solver="lbfgs")
    m.fit(X, y)
    return float(np.exp(m.coef_[0][list(X.columns).index(KID)]))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else RAW_CSV
    t0 = time.time()
    df = load(path)
    print(f"{len(df):,} households, {df['missed'].mean():.1%} missed ({time.time() - t0:.0f}s)")
    out = {"n": int(len(df)), "missed_rate": float(df["missed"].mean())}

    # 1. baseline
    out["baseline"] = odds_ratio(df)
    print(f"1. baseline odds ratio per child 4-11: {out['baseline']:.3f}")

    # 2. income levels (relative to the poverty line); only households above 225% FPL can be missed
    bands = [(2.25, 3, "225% to 300% of poverty line"), (3, 4, "300% to 400%"), (4, 5, "400% to 500%"),
             (5, 7, "500% to 700%"), (7, np.inf, "Above 700%")]
    inc = []
    for lo, hi, label in bands:
        d = df[(df["fpl_ratio"] >= lo) & (df["fpl_ratio"] < hi)]
        inc.append({"label": label, "n": int(len(d)), "missed_rate": float(d["missed"].mean()),
                    "odds_ratio": odds_ratio(d)})
    above = df[df["fpl_ratio"] >= 2.25]
    out["above_225"] = odds_ratio(above)
    out["income_bands"] = inc
    print("2. income bands:", [(b["label"], round(b["odds_ratio"] or 0, 2)) for b in inc])

    # 3. regions and household structure
    reg = []
    for p, d in df.groupby("puma"):
        reg.append({"puma": p, "name": puma_short_name(p), "n": int(len(d)), "odds_ratio": odds_ratio(d, region=False)})
    out["regions"] = reg
    adults = []
    for k, label in [(1, "1 adult"), (2, "2 adults"), (3, "3 or more adults")]:
        d = df[df["no_adult"] == k] if k < 3 else df[df["no_adult"] >= 3]
        adults.append({"label": label, "n": int(len(d)), "odds_ratio": odds_ratio(d)})
    out["adults"] = adults
    ors = [r["odds_ratio"] for r in reg if r["odds_ratio"]]
    print(f"3. regions: {sum(o > 1 for o in ors)}/{len(ors)} above 1, range {min(ors):.2f} to {max(ors):.2f}")

    # 4. alternative specifications
    out["specs"] = [
        {"label": "Baseline: household makeup + region", "odds_ratio": out["baseline"]},
        {"label": "Without region", "odds_ratio": odds_ratio(df, region=False)},
        {"label": "Adding income (log)", "odds_ratio": odds_ratio(df, extra=["log_income"])},
        {"label": "Adding local rent level", "odds_ratio": odds_ratio(df, extra=["tract_rent_index"])},
        {"label": "Only households above 225% FPL", "odds_ratio": out["above_225"]},
    ]
    print("4. specs:", [(s["label"], round(s["odds_ratio"], 2)) for s in out["specs"]])

    # 5. bootstrap (150,000-household resamples)
    boots = []
    for _ in range(60):
        idx = RNG.integers(0, len(df), 150_000)
        boots.append(odds_ratio(df.iloc[idx].reset_index(drop=True)))
    out["bootstrap"] = {"low": float(np.percentile(boots, 2.5)), "high": float(np.percentile(boots, 97.5)),
                        "draws": len(boots)}
    print(f"5. bootstrap 95%: {out['bootstrap']['low']:.3f} to {out['bootstrap']['high']:.3f}")

    # 6. machine learning: gradient boosting, same inputs, counterfactual one more child
    X = design(df).astype(np.float32)
    y = df["missed"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=0)
    gb.fit(Xtr, ytr)
    lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    auc_gb = roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])
    auc_lr = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])
    samp = Xte.sample(100_000, random_state=3)
    plus = samp.copy()
    plus[KID] += 1
    p0, p1 = gb.predict_proba(samp)[:, 1], gb.predict_proba(plus)[:, 1]
    implied_or = float(np.mean(p1) / (1 - np.mean(p1)) / (np.mean(p0) / (1 - np.mean(p0))))
    # effect by number of children already in the household
    by_kids = []
    for k in range(0, 3):
        mk = samp[KID].values == k
        if mk.sum() > 500:
            by_kids.append({"label": f"{k} children 4-11 now" if k != 1 else "1 child 4-11 now",
                            "from": float(p0[mk].mean()), "to": float(p1[mk].mean())})
    out["ml"] = {"model": "Gradient boosting (HistGradientBoostingClassifier)", "auc_gb": float(auc_gb),
                 "auc_lr": float(auc_lr), "p_before": float(p0.mean()), "p_after": float(p1.mean()),
                 "implied_odds_ratio": implied_or, "share_increase": float((p1 > p0).mean()), "by_kids": by_kids}
    print(f"6. ML: AUC gb {auc_gb:.3f} vs logit {auc_lr:.3f}; +1 child moves chance "
          f"{p0.mean():.1%} -> {p1.mean():.1%} (implied OR {implied_or:.2f})")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "robustness.json").write_text(json.dumps(out, indent=1))
    print(f"Saved {PROCESSED / 'robustness.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
