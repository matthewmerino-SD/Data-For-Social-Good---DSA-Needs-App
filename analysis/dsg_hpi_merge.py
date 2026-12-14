"""
Data for Social Good: merge Healthy Places Index (HPI) 3.0 onto 2020 tracts

Run AFTER run_all.py (needs outputs/tract_enriched.csv). Needs internet on first run.

The catch: HPI 3.0 is published on 2010 census tracts (628 in San Diego County);
our data uses 2020 tracts (732). So we:
  1. Download HPI 3.0 for San Diego County (County of San Diego GIS service)
  2. Download the Census 2020-to-2010 tract relationship file (California)
  3. Give each 2020 tract the land-area-weighted average of the 2010 tracts it overlaps
  4. Merge onto tract_enriched.csv and answer Question 2 (hidden need vs HPI)

If a download fails, download the file by hand and set the matching *_LOCAL path:
  HPI:   https://www.healthyplacesindex.org (Data > download, HPI 3.0, tract level, CSV)
  Tract: https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_st06.txt

Note: HPI percentile, higher = healthier conditions.

How to run in PyCharm:  pip install pandas requests
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT_DIR = Path(__file__).resolve().parent / "outputs"
APP_EXTERNAL = Path(__file__).resolve().parents[1] / "data" / "external"
TRACTS_ENRICHED = OUT_DIR / "tract_enriched.csv"
CACHE_DIR = Path(__file__).resolve().parent / "external_data"

HPI_URL = ("https://gis-public.sandiegocounty.gov/arcgis/rest/services/"
           "sdep_warehouse/HLTH_HPI_3_0/MapServer/0/query")
XWALK_URL = ("https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/"
             "tab20_tract20_tract10_st06.txt")
HPI_LOCAL = None    # e.g. Path("hpi_3_tracts.csv") if you downloaded HPI by hand
XWALK_LOCAL = None  # e.g. Path("tab20_tract20_tract10_st06.txt")

HEALTHY_PCTILE = 50     # HPI percentile at or above this = "looks healthy"
HIGH_NEED_QUANTILE = 0.75  # tract short rate in the top quarter = "high need"


# ================================================================ downloads
def download_hpi():
    cache = CACHE_DIR / "hpi_3_0_san_diego.csv"
    if HPI_LOCAL:
        return pd.read_csv(HPI_LOCAL)
    if cache.exists():
        return pd.read_csv(cache)
    rows, offset = [], 0
    while True:
        r = requests.get(HPI_URL, params={
            "where": "1=1", "outFields": "*", "returnGeometry": "false",
            "f": "json", "resultOffset": offset, "resultRecordCount": 1000}, timeout=60)
        r.raise_for_status()
        js = r.json()
        if "error" in js:
            raise RuntimeError(f"HPI service error: {js['error']}")
        feats = [f["attributes"] for f in js.get("features", [])]
        rows += feats
        if not js.get("exceededTransferLimit") or not feats:
            break
        offset += len(feats)
    hpi = pd.DataFrame(rows)
    CACHE_DIR.mkdir(exist_ok=True)
    hpi.to_csv(cache, index=False)
    print(f"Downloaded HPI: {len(hpi)} rows -> {cache}")
    return hpi


def download_crosswalk():
    cache = CACHE_DIR / "tab20_tract20_tract10_st06.txt"
    path = XWALK_LOCAL or cache
    if not path.exists():
        r = requests.get(XWALK_URL, timeout=120)
        r.raise_for_status()
        CACHE_DIR.mkdir(exist_ok=True)
        cache.write_bytes(r.content)
        print(f"Downloaded tract relationship file -> {cache}")
    x = pd.read_csv(path, sep="|", dtype=str,
                    usecols=["GEOID_TRACT_20", "GEOID_TRACT_10", "AREALAND_TRACT_20", "AREALAND_PART"])
    x = x[x["GEOID_TRACT_20"].str.startswith("06073")].copy()
    for c in ["AREALAND_TRACT_20", "AREALAND_PART"]:
        x[c] = x[c].astype(float)
    return x


# ================================================================ clean HPI
def find_tract_id(hpi):
    """Find the tract ID column and return 11-digit 2010 GEOIDs."""
    candidates = [c for c in hpi.columns if re.search(r"geoid|tract|^ct|fips", c, re.I)]
    for c in candidates:
        s = hpi[c].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        if s.str.fullmatch(r"6073\d{6}").mean() > 0.9:
            return "0" + s
        if s.str.fullmatch(r"06073\d{6}").mean() > 0.9:
            return s
        if s.str.fullmatch(r"\d{4,6}(\.\d{1,2})?").mean() > 0.9:  # tract number like 83.05
            num = s.astype(float)
            return "06073" + (num * 100).round().astype(int).astype(str).str.zfill(6)
    raise ValueError(f"No tract ID column found. Columns: {list(hpi.columns)}")


def numeric_hpi_columns(hpi):
    keep = []
    for c in hpi.columns:
        if re.search(r"objectid|shape|fid|geoid|tract|fips|county|zip|name", c, re.I):
            continue
        if pd.api.types.is_numeric_dtype(hpi[c]) and hpi[c].nunique() > 4:
            keep.append(c)
    return keep


def main_score_column(cols):
    for pattern in [r"^hpi.*pctile$|^hpi.*pct$", r"hpi.*pctile|hpi.*percentile", r"pctile|percentile"]:
        hits = [c for c in cols if re.search(pattern, c, re.I)]
        state = [c for c in hits if not re.search(r"county|sd|local", c, re.I)]
        if state or hits:
            return (state or hits)[0]
    raise ValueError(f"No HPI percentile column found among: {cols}")


# ================================================================ 2010 -> 2020
def to_2020(hpi, x, value_cols):
    w = x.merge(hpi, left_on="GEOID_TRACT_10", right_on="geoid10", how="inner")
    w["w"] = w["AREALAND_PART"] / w["AREALAND_TRACT_20"]
    w = w[w["w"] > 0]
    out = {}
    for c in value_cols:
        ok = w[c].notna() & (w[c] > -999)  # some services use -999 for missing
        g = w[ok].groupby("GEOID_TRACT_20")
        out[c] = g.apply(lambda d: np.average(d[c], weights=d["w"]))
    res = pd.DataFrame(out)
    res["hpi_main_overlap"] = w.groupby("GEOID_TRACT_20")["w"].max()
    res.index.name = "geoid"
    return res


# ================================================================ Question 2
def question2(t, score):
    print("\n" + "=" * 70 + "\nQUESTION 2: where is the hidden need?\n" + "=" * 70)
    r = t[(t["households"] >= 100) & t[score].notna()].copy()
    print(f"Tracts with HPI and 100+ households: {len(r)}")
    print(f"Correlation, HPI percentile vs share short:  {r[score].corr(r['short_rate_shrunk']):.2f}")
    print(f"Correlation, HPI percentile vs hidden-need gap: {r[score].corr(r['hidden_need_gap']):.2f}")

    high_need = r["short_rate_shrunk"] >= r["short_rate_shrunk"].quantile(HIGH_NEED_QUANTILE)
    healthy = r[score] >= HEALTHY_PCTILE
    r["q2_group"] = np.select(
        [healthy & high_need, ~healthy & high_need, healthy & ~high_need],
        ["HIDDEN NEED: healthy on HPI, high budget need",
         "Known need: low HPI, high budget need",
         "Healthy on both"],
        "Low HPI, lower budget need")
    tab = r.groupby("q2_group").agg(tracts=("households", "size"), households=("households", "sum"),
                                    avg_short=("short_rate_shrunk", "mean"), avg_hpi=(score, "mean"))
    print(tab.to_string(formatters={"avg_short": "{:.0%}".format, "avg_hpi": "{:.0f}".format,
                                    "households": "{:,}".format}))

    hidden = r[r["q2_group"].str.startswith("HIDDEN")].sort_values("short_rate_shrunk", ascending=False)
    cols = ["puma", "households", score, "short_rate_shrunk", "below_225fpl_rate",
            "hidden_need_gap", "cost_index"]
    print("\nTop hidden-need tracts:")
    print(hidden[cols].head(15).to_string(formatters={
        score: "{:.0f}".format, "short_rate_shrunk": "{:.0%}".format,
        "below_225fpl_rate": "{:.0%}".format, "hidden_need_gap": "{:.0%}".format,
        "cost_index": "{:.0f}".format}))
    hidden.to_csv(OUT_DIR / "q2_hidden_need_tracts.csv")
    return r["q2_group"]


def main():
    if not TRACTS_ENRICHED.exists():
        raise FileNotFoundError("Run run_all.py first: outputs/tract_enriched.csv is missing")
    tracts = pd.read_csv(TRACTS_ENRICHED, dtype={"geoid": str, "puma": str}).set_index("geoid")

    hpi = download_hpi()
    print(f"HPI columns: {list(hpi.columns)}")
    hpi["geoid10"] = find_tract_id(hpi)
    value_cols = numeric_hpi_columns(hpi)
    score = main_score_column(value_cols)
    print(f"Using '{score}' as the main HPI percentile; also carrying {len(value_cols) - 1} other columns")

    x = download_crosswalk()
    hpi20 = to_2020(hpi, x, value_cols)
    prefix = lambda c: c if c.lower().startswith("hpi") else f"hpi_{c}"
    hpi20 = hpi20.rename(columns=prefix)
    score = prefix(score)

    t = tracts.join(hpi20, how="left")
    matched = t[score].notna()
    print(f"\nMatched {matched.sum()} of {len(t)} 2020 tracts to HPI")
    print(f"Tracts that are a blend of several 2010 tracts (largest piece <90%): "
          f"{(t['hpi_main_overlap'] < 0.9).sum()}")
    if (~matched).any():
        print("Unmatched 2020 tracts (often water, military or new tracts):", list(t.index[~matched])[:10])

    t["q2_group"] = question2(t, score)
    t.to_csv(OUT_DIR / "tract_enriched_with_hpi.csv")
    print(f"\nSaved {OUT_DIR / 'tract_enriched_with_hpi.csv'}")
    if APP_EXTERNAL.parent.exists():  # inside the app repo: hand the file to the app
        APP_EXTERNAL.mkdir(exist_ok=True)
        t.to_csv(APP_EXTERNAL / "tract_enriched_with_hpi.csv")
        print(f"Copied to {APP_EXTERNAL} -> now run: python scripts/build_data.py")


if __name__ == "__main__":
    main()
