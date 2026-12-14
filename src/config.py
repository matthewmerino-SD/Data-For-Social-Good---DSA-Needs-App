"""Metric registry: every measure the app can map, chart or answer questions about."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED = DATA_DIR / "processed"
GEO_DIR = DATA_DIR / "geo"
RAW_CSV = DATA_DIR / "raw" / "san_diego_ca_hlb_hackathon_2024_20260811.csv"
HPI_FILE = DATA_DIR / "external" / "hpi_tracts.csv"  # HPI API download, 2020 tracts (geoid, value, percentile)

COUNTY_ID = "06073"
MIN_RELIABLE_HH = 100

# (column stem in raw data, display label)
COMPONENTS = [
    ("housing", "Housing"),
    ("childcare", "Childcare"),
    ("transp", "Transportation"),
    ("healthcare", "Healthcare"),
    ("food", "Food"),
    ("other", "Other essentials"),
    ("broadband", "Broadband"),
]
COMPONENT_LABEL = dict(COMPONENTS)

TIERS = ["Covered", "Near miss", "Short", "Extremely short", "Crisis ($0 income)"]
TIER_COLORS = ["#9ecae1", "#c6dbef", "#fd8d3c", "#e6550d", "#a63603"]


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    group: str
    fmt: str            # pct | usd | musd | ratio | idx | num
    worse: str = "high"  # which direction is more severe: "high" or "low"
    description: str = ""


_M = [
    # ---- Need
    Metric("pct_short", "Households below budget", "Need", "pct",
           description="Share of households whose income is below their Household Living Budget."),
    Metric("pct_short_people", "People below budget", "Need", "pct",
           description="Share of people living in households below budget (larger households weigh more)."),
    Metric("pct_hidden", "Hidden need: below budget but above 225% FPL", "Need", "pct",
           description="Share of households below budget but above 225% of the poverty line: the need poverty-based cutoffs miss. Equals (share below budget) minus (share below 225% FPL), since everyone under 225% FPL is also below budget."),
    Metric("pct_near_miss", "Near miss (covering budget by less than 10%)", "Need", "pct",
           description="Households just above the line: one shock away from falling short."),
    # ---- Depth
    Metric("pct_extreme", "Extremely short (more than 50% below budget)", "Depth", "pct",
           description="Share of households earning less than half of what their basic budget costs."),
    Metric("pct_crisis", "Crisis: $0 income", "Depth", "pct",
           description="Share of households reporting zero or negative income for the year."),
    Metric("median_gap", "Median annual shortfall (short households)", "Depth", "usd",
           description="Median dollars per year short households need to reach their budget."),
    Metric("total_gap_musd", "Total annual shortfall ($M)", "Depth", "musd",
           description="Sum of all shortfalls in the area, in millions of dollars per year."),
    Metric("median_income_to_budget", "Median income-to-budget ratio", "Depth", "ratio", "low",
           description="Income divided by budget. 1.0 = breaks even; lower is more severe."),
    # ---- Context
    Metric("median_income", "Median household income", "Context", "usd", "low",
           description="Median annual household income (2024 dollars)."),
    Metric("cost_index", "Cost index: 2 adults + 2 kids (county median = 100)", "Context", "idx",
           description="Pre-tax monthly budget for the same family in every area. Isolates cost of place."),
    Metric("hpi_pctile", "Healthy Places Index percentile (higher = healthier)", "Context", "num", "low",
           description="HPI 3.0 statewide percentile (0 = least healthy, 100 = healthiest), on 2020 tracts."),
]
for stem, label in COMPONENTS:
    _M.append(Metric(f"burden_{stem}", f"{label}: median % of income", "Burden", "pct",
                     description=f"Median share of household income needed for {label.lower()} "
                                 f"(households with income and a {label.lower()} cost)."))
_M += [
    Metric("pct_housing_burden50", "Severely housing-burdened (rent over 50% of income)", "Burden", "pct",
           description="Required rent above half of household income (HUD severe cost burden)."),
    Metric("pct_childcare_burden7", "Childcare above 7% of income", "Burden", "pct",
           description="Among households with childcare costs, share paying more than the federal 7% benchmark."),
]
for stem, label in COMPONENTS:
    _M.append(Metric(f"share_{stem}", f"{label}: share of budget", "Budget share", "pct",
                     description=f"{label} as a share of the pre-tax Household Living Budget."))
for stem, label in COMPONENTS:
    _M.append(Metric(f"avg_{stem}", f"{label}: average monthly cost", "Monthly cost", "usd",
                     description=f"Average required monthly {label.lower()} cost per household."))

METRICS = _M
METRIC = {m.key: m for m in METRICS}
GROUPS = ["Need", "Depth", "Burden", "Budget share", "Monthly cost", "Context"]


def available_metrics(columns):
    return [m for m in METRICS if m.key in columns]


def fmt_value(v, fmt):
    try:
        if v is None or v != v:  # NaN
            return "n/a"
    except TypeError:
        return str(v)
    if fmt == "pct":
        return f"{v:.1%}"
    if fmt == "usd":
        return f"${v:,.0f}"
    if fmt == "musd":
        return f"${v:,.1f}M"
    if fmt == "ratio":
        return f"{v:.2f}"
    if fmt == "idx":
        return f"{v:.0f}"
    if fmt == "num":
        return f"{v:,.0f}"
    return str(v)


def tract_label(geoid):
    """06073009510 -> 'Tract 95.10'"""
    code = str(geoid)[-6:]
    num = int(code[:4])
    suffix = code[4:]
    return f"Tract {num}" + ("" if suffix == "00" else f".{suffix}")


# Official 2020 PUMA names (US Census Bureau, 2020_PUMA_Names.pdf), San Diego County
PUMA_NAMES = {
    "07301": "San Diego County (Northwest)--Oceanside City & Camp Pendleton",
    "07302": "San Diego County (North & East)--Fallbrook, Alpine & Valley Center",
    "07306": "San Diego County (Northwest)--Escondido City (East)",
    "07307": "San Diego County (Central)--Lakeside, Winter Gardens & Ramona",
    "07308": "San Diego County (Central)--San Diego (Northeast/Rancho Bernardo) & Poway Cities",
    "07310": "San Diego County (West)--San Diego City (Southwest/Central Coastal)",
    "07311": "San Diego County (West Central)--San Diego City (Northwest/Del Mar Mesa)",
    "07312": "San Diego County (Central)--San Diego City (Central/Mira Mesa & University Heights)",
    "07313": "San Diego County (Central)--El Cajon & Santee Cities",
    "07314": "San Diego County (Central)--San Diego (East Central/Navajo) & La Mesa Cities",
    "07315": "San Diego County (West Central)--San Diego City (Central/Clairemont & Kearny Mesa)",
    "07316": "San Diego County (South Central)--San Diego City (Central/Centre City & Balboa Park)",
    "07317": "San Diego County (South Central)--San Diego City (Central/Mid-City)",
    "07322": "San Diego County (South)--San Diego City (South/Otay Mesa & South Bay)",
    "07323": "San Diego County (Northwest)--Vista City",
    "07324": "San Diego County (Northwest)--Carlsbad City",
    "07325": "San Diego County (Northwest)--San Marcos & Escondido (West) Cities",
    "07326": "San Diego County (West)--San Diego (Northwest/San Dieguito) & Encinitas Cities",
    "07327": "San Diego County (South)--San Diego City (Southeast/Encanto & Skyline)",
    "07328": "San Diego County (South Central)--Lemon Grove City, La Presa & Spring Valley",
    "07329": "San Diego County (Southwest)--Sweetwater Region--Chula Vista City (East)",
    "07330": "San Diego County (Southwest)--Chula Vista (West) & National City Cities",
}


def puma_short_name(code):
    """'San Diego County (South)--San Diego City (Southeast/Encanto & Skyline)'
    -> 'San Diego City (Southeast/Encanto & Skyline)'"""
    full = PUMA_NAMES.get(str(code).zfill(5))
    if not full:
        return f"PUMA {code}"
    return full.split("--", 1)[1].replace("--", ", ")


# Short labels for buttons (the full label still shows in captions and charts)
SHORT = {
    "pct_short": "Households below budget", "pct_short_people": "People below budget", "pct_hidden": "Hidden need",
    "pct_near_miss": "Near miss", "pct_extreme": "Extremely short", "pct_crisis": "$0 income",
    "median_gap": "Median shortfall", "total_gap_musd": "Total shortfall",
    "median_income_to_budget": "Income ÷ budget", "pct_housing_burden50": "Rent > 50% of income",
    "pct_childcare_burden7": "Childcare > 7% of income", "median_income": "Median income",
    "cost_index": "Cost index", "hpi_pctile": "HPI percentile",
}
for _stem, _label in COMPONENTS:
    SHORT[f"burden_{_stem}"] = f"{_label} (% of income)"
    SHORT[f"share_{_stem}"] = _label
    SHORT[f"avg_{_stem}"] = _label


def short_label(key):
    return SHORT.get(key, METRIC[key].label if key in METRIC else key)
