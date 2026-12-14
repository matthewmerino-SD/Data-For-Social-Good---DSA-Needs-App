"""
Data for Social Good: run the full analysis in one go

Folder layout (keep all files together):
  run_all.py                    <- run this one
  dsg_initial_analysis.py       validation + Q1 who is missed, Q3 drivers, Q4 depth, Q5 geography
  dsg_shortfall_model.py        gradient boosting vs logistic regression (with / without income)
  dsg_model_by_geography.py     same models at County, PUMA, (SRA), (ZIP), Tract
  dsg_aid_simulation.py         budget components as %, aid what-if, model with component %
  dsg_loglog_logit.py           logit with dummies + log, threshold table, log-log elasticities,
                                all vs dropping $0-income households
  dsg_transformations.py        new variables (tiers, burdens, cost index, shrinkage, percentiles),
                                saves enriched household + tract tables for the dashboard

Setup in PyCharm:
  1. Open this folder as a project
  2. Terminal:  pip install -r requirements.txt
  3. Set DATA_PATH below to where your CSV lives
  4. Right-click run_all.py > Run
Results print to the console; CSVs and charts save to ./outputs
Total runtime: about 8 minutes
"""

import time
from pathlib import Path

import dsg_aid_simulation
import dsg_initial_analysis
import dsg_loglog_logit
import dsg_model_by_geography
import dsg_shortfall_model
import dsg_transformations

# ---- EDIT THIS ----
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "san_diego_ca_hlb_hackathon_2024_20260811.csv"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
# -------------------

STEPS = [
    ("1/6 Initial analysis (questions 1, 3, 4, 5)", dsg_initial_analysis),
    ("2/6 Shortfall prediction models", dsg_shortfall_model),
    ("3/6 Models by geography level", dsg_model_by_geography),
    ("4/6 Budget % and aid simulation", dsg_aid_simulation),
    ("5/6 Logit fixes, thresholds, log-log, $0-income scenario", dsg_loglog_logit),
    ("6/6 Transformations + enriched household and tract tables", dsg_transformations),
]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH.resolve()}  (edit DATA_PATH in run_all.py)")
    OUT_DIR.mkdir(exist_ok=True)
    for title, module in STEPS:
        module.DATA_PATH = DATA_PATH
        module.OUT_DIR = OUT_DIR
        print("\n" + "#" * 70 + f"\n# {title}\n" + "#" * 70)
        start = time.time()
        module.main()
        print(f"\n[{title} finished in {time.time() - start:.0f}s]")
    print(f"\nAll done. Outputs in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
