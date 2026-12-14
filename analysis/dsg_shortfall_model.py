"""
Data for Social Good: predicting who will be short, and who will be extremely short

IMPORTANT: in this data, "short" is a formula: hh_income < hlb_year, and hlb_year is
built from household makeup + tract costs. A model given exact income and the budget
columns just relearns that formula (about 100% accuracy, no insight). So we only give
models information a nonprofit could realistically know at intake:

  Model A ("intake form"): household makeup + location + INCOME BRACKET (not exact income)
  Model B ("no income"):   household makeup + location only

Target (3 classes): 0 = not short, 1 = short (gap up to 50% of budget),
                    2 = extremely short (gap over 50% of budget)

How to run in PyCharm:  pip install pandas scikit-learn matplotlib
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("san_diego_ca_hlb_hackathon_2024_20260811.csv")
OUT_DIR = Path("outputs")
SAMPLE_N = 300_000  # set to None to use all 1.17M rows (slower)
SEED = 42

LABELS = ["Not short", "Short", "Extremely short"]
INCOME_ORDER = [  # ACS S1901 bands, lowest to highest
    "Less than $15,000", "$15,000 to $24,999", "$25,000 to $34,999",
    "$35,000 to $49,999", "$50,000 to $74,999", "$75,000 to $99,999",
    "$100,000 to $149,999", "$150,000 to $199,999", "$200,000 or more",
]
HOUSEHOLD = ["no_adult", "no_teenager", "no_schooler", "no_preschooler",
             "no_toddler", "no_infant", "hh_size"]


def load():
    df = pd.read_csv(DATA_PATH, dtype={"geoid": str, "puma": str}, low_memory=False)
    if SAMPLE_N:
        df = df.sample(SAMPLE_N, random_state=SEED)

    gap_pct = ((df["hlb_year"] - df["hh_income"]) / df["hlb_year"]).clip(lower=0)
    df["target"] = np.select([gap_pct > 0.5, gap_pct > 0], [2, 1], 0)

    # Location features: public tract cost levels for a standard household
    # (median per-adult transport, median 2-bedroom-ish rent) rather than raw tract IDs
    tract = df.groupby("geoid").agg(
        tract_rent=("housing_cost_month", "median"),
        tract_transp_per_adult=("transp_cost_month", lambda s: (s / df.loc[s.index, "no_adult"].clip(lower=1)).median()),
    )
    df = df.join(tract, on="geoid")
    df["puma_code"] = df["puma"].astype(int)

    cats = pd.Categorical(df["hh_income_cat"], categories=INCOME_ORDER, ordered=True)
    df["income_band"] = cats.codes  # 0..8, unknown = -1
    if (df["income_band"] == -1).any():
        print("Unmapped income categories:", df.loc[df["income_band"] == -1, "hh_income_cat"].unique())
    return df


def run(df, features, name):
    print("\n" + "=" * 70 + f"\n{name}\nFeatures: {features}\n" + "=" * 70)
    X, y = df[features], df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=SEED),
    }
    results = {}
    for mname, m in models.items():
        m.fit(X_tr, y_tr)
        pred, proba = m.predict(X_te), m.predict_proba(X_te)
        auc_short = roc_auc_score(y_te > 0, proba[:, 1] + proba[:, 2])
        auc_extreme = roc_auc_score(y_te == 2, proba[:, 2])
        acc = (pred == y_te).mean()
        results[mname] = (m, acc, auc_short, auc_extreme)
        print(f"\n{mname}: accuracy {acc:.1%} | AUC any short {auc_short:.3f} | AUC extremely short {auc_extreme:.3f}")

    best_name = max(results, key=lambda k: results[k][3])
    best = results[best_name][0]
    pred = best.predict(X_te)
    print(f"\nBest model: {best_name}")
    print(classification_report(y_te, pred, target_names=LABELS, digits=3))
    cm = pd.DataFrame(confusion_matrix(y_te, pred), index=[f"true {l}" for l in LABELS],
                      columns=[f"pred {l}" for l in LABELS])
    print(cm.to_string())

    sub = X_te.sample(min(20_000, len(X_te)), random_state=SEED)
    imp = permutation_importance(best, sub, y_te.loc[sub.index], n_repeats=3, random_state=SEED)
    imp = pd.Series(imp.importances_mean, index=features).sort_values()
    print("\nWhat matters most (permutation importance, accuracy drop when shuffled):")
    print(imp.sort_values(ascending=False).map("{:.3f}".format).to_string())

    imp.plot.barh(title=f"Feature importance: {name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"model_importance_{name.split()[1].strip(':').lower()}.png", dpi=150)
    plt.close()
    return results


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = load()
    print("Target mix:", df["target"].value_counts(normalize=True).sort_index()
          .rename(dict(enumerate(LABELS))).map("{:.1%}".format).to_dict())

    location = ["tract_rent", "tract_transp_per_adult", "puma_code"]
    run(df, HOUSEHOLD + location + ["income_band"], "Model A: intake form (makeup + location + income bracket)")
    run(df, HOUSEHOLD + location, "Model B: no income (makeup + location only)")


if __name__ == "__main__":
    main()
