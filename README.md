# San Diego Needs Assessment

An interactive app showing who in San Diego County can't afford basic needs, where they live, and
what the federal poverty line misses. Built by the USD MSBA Data for Social Good team with the
Data Science Alliance (DSA), Fall 2026, on DSA's Household Living Budget (HLB) synthetic population.

## Pages (left sidebar)

| Page | What it does |
|---|---|
| **Overview** | Headline numbers and key findings |
| **Map Explorer** | Pick which households to include (all, poverty line to near miss, or a custom income range on a small histogram with a drag slider), then a category and measure; PUMAs light up by severity. Click a PUMA to zoom into its tracts, click a tract for its profile, and "Reset selection" to zoom back out |
| **Insights** | Charts answering the five project questions: who, where, what drives it, how deep, geography |
| **Hidden Need vs HPI** | Tracts that look healthy on the Healthy Places Index but have high budget need |
| **Resource Finder** | One map per cost type (food, housing, childcare, healthcare, transportation): leftover food, need hot spots, pantries, SNAP stores, rentals, childcare, clinics and transit (pilot: Downtown) |
| **Aid Simulator** | What if aid covered part of one cost? How many households move up a tier, per $1M |
| **Ask the Data** | Chatbot that answers questions by looking up the app's data (needs an Anthropic API key) |
| **Methodology & Data** | Definitions, sources, caveats |

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows you can instead double-click **`run_app.bat`**, which sets up a virtual environment on first run.

The processed data in `data/processed/` is committed, so the app runs right away. The map uses
**placeholder shapes** until you download the real boundaries (step 2 below).

## Rebuilding the data

1. **Processed tables** (only if the raw data changes). Put the raw CSV in `data/raw/`, then:
   ```bash
   python scripts/build_data.py
   ```
2. **Real map boundaries** (one time, needs internet):
   ```bash
   python scripts/fetch_boundaries.py
   ```
   This downloads 2020 census tracts from the Census Bureau. PUMA outlines are made by merging each
   PUMA's tracts, so tracts and PUMAs always line up exactly.
3. **Healthy Places Index** (optional): download the HPI score for 2020 census tracts from the HPI API
   (healthyplacesindex.org), save it as `data/external/hpi_tracts.csv` (columns `geoid, name, population,
   value, percentile`), then run `python scripts/build_data.py`. The file itself is not committed; check the
   HPI terms of use before publishing it.

4. **Resource Finder** (needs internet): double-click `fetch_resources.bat`, or run
   `python scripts/fetch_resources.py`. It downloads the pilot area (Downtown & East Village): restaurants and
   meal sites (OpenStreetMap), encampment reports (City of San Diego Get It Done), SNAP stores (USDA),
   childcare centers (SANDAG), health clinics (HRSA), transit stops (SANDAG) and rent by ZIP (Zillow). For newly listed rentals, add a free
   `RENTCAST_API_KEY` to `.streamlit/secrets.toml` first. New pilot areas go in `AREAS` in `src/resources.py`.

## Chatbot setup

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your Anthropic API key.
`secrets.toml` is git-ignored, so **never put the key anywhere else in the repo**.

## Project structure

```
app.py                  entry point: sidebar navigation
views/                  one file per page
src/
  config.py             every metric: label, category, format, which direction is "worse"
  data.py               loads processed tables + boundaries
  mapview.py            builds map layers for each zoom level
  colors.py             5-step severity color scale
  charts.py             Plotly charts
  chat_tools.py         lookups the chatbot can call
  chatbot.py            Claude tool-use loop
scripts/
  build_data.py         raw CSV -> small app tables
  fetch_boundaries.py   Census tract shapes -> GeoJSON (+ merged PUMA outlines)
  make_mock_boundaries.py  placeholder shapes for offline development
analysis/               modeling scripts (gradient boosting, logit, log-log, aid simulation)
data/
  raw/                  raw household CSV (git-ignored)
  processed/            app tables (committed): area summaries plus households.npz (about 7 MB,
                        compact household rows used to recalculate the map for income segments)
  geo/                  boundary GeoJSON
  external/             hpi_tracts.csv (HPI API download, kept local)
```

## Adding a new measure

Compute it per area in `scripts/build_data.py` (`area_metrics`), then add one `Metric(...)` line in
`src/config.py`. It then appears in the map selector, the chatbot and the methodology table automatically.

## Known issues

- Map shapes are placeholders until `scripts/fetch_boundaries.py` is run.
- Levels are a higher-end estimate (44% of households vs about 1 in 3 in United Way's Real Cost Measure),
  partly because homeowners are assigned market rent and childcare is charged whenever kids are present.
- ZIP code and SRA views need crosswalk files (not yet included).
- Tracts under 100 households are flagged as unreliable.
