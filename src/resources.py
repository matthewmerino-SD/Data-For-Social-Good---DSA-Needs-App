"""Food & Resources Map: pilot areas, layer definitions, loaders and the matching logic.

Data is downloaded by scripts/fetch_resources.py into data/resources/<area>/.
Pure pandas, so everything here can be tested outside Streamlit.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .config import DATA_DIR

RES_DIR = DATA_DIR / "resources"
POSTS_FILE = DATA_DIR / "app" / "leftover_posts.json"   # posts made in the app (kept local)


@dataclass(frozen=True)
class Area:
    key: str
    name: str
    south: float
    west: float
    north: float
    east: float
    zips: tuple

    @property
    def center(self):
        return ((self.south + self.north) / 2, (self.west + self.east) / 2)

    @property
    def bounds(self):
        return [[self.south, self.west], [self.north, self.east]]

    def contains(self, lat, lng):
        return (lat >= self.south) & (lat <= self.north) & (lng >= self.west) & (lng <= self.east)


# Pilot first; add more areas here and rerun scripts/fetch_resources.py --area <key>
AREAS = {
    "downtown": Area("downtown", "Downtown & East Village", 32.698, -117.178, 32.735, -117.138,
                     ("92101", "92102", "92103", "92113")),
}
DEFAULT_AREA = "downtown"


@dataclass(frozen=True)
class Layer:
    key: str
    label: str
    color: str
    help: str

    @property
    def chip(self):  # colored dot that matches the map, for buttons and legends
        return {"leftovers": "🟢", "hotspots": "🔴", "meals": "🟠", "snap": "🟤", "childcare": "🟣",
                "rentals": "🔵", "restaurants": "⚪", "clinics": "🟡", "transit": "⚫",
                "affordable": "🏘️"}[self.key] + " " + self.label


LAYERS = [
    Layer("leftovers", "Leftover food", "#1a9850", "Restaurants with leftover meals posted for pickup"),
    Layer("hotspots", "Need hot spots", "#d7301f",
          "Clusters of encampment reports to the City's Get It Done app (grouped, never individual people)"),
    Layer("meals", "Pantries & meal sites", "#f08c00", "Food banks, pantries, soup kitchens and shelters"),
    Layer("snap", "SNAP / EBT stores", "#8c564b", "Stores that accept CalFresh (SNAP) benefits"),
    Layer("childcare", "Childcare centers", "#7b4fb3", "Licensed childcare centers and their capacity"),
    Layer("affordable", "Affordable housing", "#0b7285",
          "Income-restricted apartments: tax-credit (LIHTC), public housing and HUD-assisted properties"),
    Layer("rentals", "Rentals", "#1f6fb2", "Rental listings, highlighted when new and within budget"),
    Layer("clinics", "Health clinics", "#e0b000",
          "Community health centers: federally funded clinics that charge on a sliding scale by income"),
    Layer("transit", "Transit stops", "#2b2b2b", "MTS bus and trolley stops"),
    Layer("restaurants", "Other restaurants", "#8c96a0", "Restaurants without a leftover post right now"),
]
LAYER = {l.key: l for l in LAYERS}
DEFAULT_LAYERS = ["leftovers", "hotspots", "meals"]

FILES = {
    "restaurants": "restaurants.csv", "meals": "meal_sites.csv", "snap": "snap_stores.csv",
    "childcare": "childcare.csv", "encampments": "encampment_reports.csv", "zori": "zori.csv",
    "rentals": "rentals.csv", "clinics": "clinics.csv", "transit": "transit_stops.csv",
    "affordable": "affordable_housing.csv",
    "zcta": "zcta.geojson", "meta": "meta.json",
}

DEMO_FOODS = {
    "pizza": ["Pizza slices", "Whole pizzas", "Garlic knots"],
    "mexican": ["Burritos", "Rice and beans", "Tacos (meat on the side)", "Tamales"],
    "sandwich": ["Sandwiches", "Wraps", "Salads"],
    "coffee_shop": ["Pastries", "Muffins and bagels", "Sandwiches"],
    "bakery": ["Bread loaves", "Pastries", "Day-old bagels"],
    "asian": ["Fried rice", "Noodles", "Rice bowls"],
    "american": ["Burgers", "Chicken and sides", "Pasta trays"],
    "": ["Prepared meals", "Rice and vegetables", "Soup", "Pasta trays", "Sandwiches"],
}


# ------------------------------------------------------------------ loading
def area_dir(area_key):
    return RES_DIR / area_key


def available(area_key):
    d = area_dir(area_key)
    return {k: (d / f).exists() for k, f in FILES.items()}


def _csv(area_key, key, **kw):
    p = area_dir(area_key) / FILES[key]
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"zip": str, "id": str}, **kw)
    return df if len(df) else None


def load(area_key):
    """All layers for an area as a dict of DataFrames (None when a source wasn't downloaded)."""
    out = {k: _csv(area_key, k) for k in ["restaurants", "meals", "snap", "childcare", "encampments",
                                         "zori", "rentals", "clinics", "transit", "affordable"]}
    extra = area_dir(area_key) / "meal_sites_extra.csv"   # hand-added meal providers (edit in Excel)
    if extra.exists():
        x = pd.read_csv(extra, dtype={"id": str, "zip": str}).dropna(subset=["lat", "lng"])
        if len(x):
            x["id"] = x["id"].fillna(pd.Series([f"x{i}" for i in range(len(x))], index=x.index))
            out["meals"] = pd.concat([out["meals"], x], ignore_index=True) if out["meals"] is not None else x
    if out["encampments"] is not None:
        out["encampments"]["date"] = pd.to_datetime(out["encampments"]["date"], errors="coerce")
    if out["rentals"] is not None and "listed" in out["rentals"]:
        out["rentals"]["listed"] = pd.to_datetime(out["rentals"]["listed"], errors="coerce", utc=True
                                                  ).dt.tz_localize(None)
    p = area_dir(area_key) / FILES["zcta"]
    out["zcta"] = json.loads(p.read_text()) if p.exists() else None
    p = area_dir(area_key) / FILES["meta"]
    out["meta"] = json.loads(p.read_text()) if p.exists() else {}
    return out


# ------------------------------------------------------------------ geometry helpers
def miles(lat1, lng1, lat2, lng2):
    """Great-circle distance in miles (works with numpy arrays)."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def walk_minutes(mi):
    return mi / 3.0 * 60 * 1.25  # 3 mph, plus 25% because streets aren't straight lines


# ------------------------------------------------------------------ hot spots
def hotspots(enc, days, now=None, cell_m=200, min_reports=3):
    """Group encampment reports into ~200 m cells. Returns one row per hot spot with its report
    count, center and a 0-1 intensity. Individual reports are never shown."""
    if enc is None or enc.empty:
        return pd.DataFrame(columns=["lat", "lng", "reports", "last", "intensity", "id"])
    now = now or enc["date"].max()
    e = enc[enc["date"] >= now - timedelta(days=days)].copy()
    if e.empty:
        return pd.DataFrame(columns=["lat", "lng", "reports", "last", "intensity", "id"])
    dlat = cell_m / 111_320
    dlng = cell_m / (111_320 * math.cos(math.radians(e["lat"].mean())))
    e["cy"] = np.floor(e["lat"] / dlat).astype(int)
    e["cx"] = np.floor(e["lng"] / dlng).astype(int)
    g = e.groupby(["cy", "cx"]).agg(lat=("lat", "mean"), lng=("lng", "mean"), reports=("lat", "size"),
                                     last=("date", "max")).reset_index()
    g = g[g["reports"] >= min_reports].sort_values("reports", ascending=False).reset_index(drop=True)
    if g.empty:
        return g.assign(intensity=[], id=[])
    g["intensity"] = (np.sqrt(g["reports"]) / np.sqrt(g["reports"].max())).round(3)
    g["id"] = "hs" + g["cy"].astype(str) + "_" + g["cx"].astype(str)
    return g.drop(columns=["cy", "cx"])


# ------------------------------------------------------------------ leftovers (demo + app posts)
def _h(s):
    return int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)


def _cuisine_key(row):
    c = str(row.get("cuisine") or "").lower()
    kind = str(row.get("kind") or "")
    for k in ["pizza", "mexican", "sandwich", "coffee_shop", "bakery"]:
        if k in c or k == kind:
            return k
    if any(x in c for x in ["chinese", "japanese", "thai", "vietnamese", "korean", "sushi", "asian", "ramen"]):
        return "asian"
    if any(x in c for x in ["burger", "american", "chicken", "bbq", "diner"]):
        return "american"
    return ""


def demo_posts(restaurants, now=None, share=0.3):
    """Sample leftover posts for about 30% of real restaurants, stable from day to day.
    Clearly labeled as demo data everywhere they appear."""
    if restaurants is None or restaurants.empty:
        return pd.DataFrame()
    now = now or datetime.now()
    day = now.strftime("%Y-%m-%d")
    rows = []
    for _, r in restaurants.iterrows():
        h = _h(f"{r['id']}{day}")
        if h % 100 >= share * 100:
            continue
        foods = DEMO_FOODS[_cuisine_key(r)]
        start = 19 + h % 4  # pickup from 7 to 10 pm
        rows.append({
            "post_id": f"demo-{r['id']}", "restaurant_id": r["id"], "name": r["name"], "lat": r["lat"],
            "lng": r["lng"], "address": r.get("address", ""), "food": foods[h % len(foods)],
            "portions": 5 + (h >> 4) % 36, "pickup": f"{start % 12 or 12}:00 to {(start + 1) % 12 or 12}:30 pm",
            "posted_hours_ago": 1 + (h >> 8) % 6, "source": "Demo", "status": "Available",
        })
    return pd.DataFrame(rows)


def load_posts():
    try:
        return json.loads(POSTS_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_post(post):
    posts = load_posts()
    posts.append(post)
    POSTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    POSTS_FILE.write_text(json.dumps(posts, indent=1, default=str))


def set_post_status(post_id, status):
    posts = load_posts()
    for p in posts:
        if p["post_id"] == post_id:
            p["status"] = status
    POSTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    POSTS_FILE.write_text(json.dumps(posts, indent=1, default=str))


def app_posts(area, now=None):
    """Posts entered in the app, for this area, that haven't expired."""
    now = now or datetime.now()
    rows = []
    for p in load_posts():
        if p.get("area") != area.key or p.get("status") == "Picked up":
            continue
        try:
            if datetime.fromisoformat(p["expires"]) < now:
                continue
            hrs = max(0, int((now - datetime.fromisoformat(p["posted"])).total_seconds() // 3600))
        except (KeyError, ValueError):
            hrs = 0
        rows.append({**p, "posted_hours_ago": hrs, "source": "Posted in app"})
    return pd.DataFrame(rows)


def all_posts(area, restaurants, now=None, include_demo=True):
    parts = [app_posts(area, now)]
    if include_demo:
        parts.append(demo_posts(restaurants, now))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ------------------------------------------------------------------ matching
def match(posts, spots, meals=None):
    """For every leftover post: the nearest need hot spot and the nearest pantry / meal site."""
    if posts is None or posts.empty:
        return pd.DataFrame()
    out = posts[["post_id", "name", "food", "portions", "pickup", "source", "lat", "lng"]].copy()
    if spots is not None and len(spots):
        d = miles(out["lat"].values[:, None], out["lng"].values[:, None],
                  spots["lat"].values[None, :], spots["lng"].values[None, :])
        j = d.argmin(axis=1)
        out["hotspot_id"] = spots["id"].values[j]
        out["hotspot_reports"] = spots["reports"].values[j]
        out["hotspot_mi"] = d[np.arange(len(out)), j]
        out["hotspot_walk"] = walk_minutes(out["hotspot_mi"]).round().astype(int)
    if meals is not None and len(meals):
        d = miles(out["lat"].values[:, None], out["lng"].values[:, None],
                  meals["lat"].values[None, :], meals["lng"].values[None, :])
        j = d.argmin(axis=1)
        out["meal_site"] = meals["name"].values[j]
        out["meal_mi"] = d[np.arange(len(out)), j]
    return out.sort_values("portions", ascending=False).reset_index(drop=True)


def nearest(df, lat, lng, n=3):
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.assign(mi=miles(lat, lng, df["lat"].values, df["lng"].values))
    return d.nsmallest(n, "mi")


# ------------------------------------------------------------------ rent and the living budget
def area_budget(tract, tract_geo, area):
    """Household-weighted averages of the living-budget costs for tracts whose center is in the area."""
    ids = []
    for f in tract_geo["features"]:
        geom = f["geometry"]
        ring = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
        lng = sum(p[0] for p in ring) / len(ring)
        lat = sum(p[1] for p in ring) / len(ring)
        if area.contains(lat, lng):
            ids.append(f["properties"]["id"])
    t = tract[tract.index.isin(ids)]
    if t.empty:
        return {}, ids
    w = t["households"]
    avg = lambda c: float((t[c] * w).sum() / w.sum()) if c in t else float("nan")  # noqa: E731
    return {
        "tracts": len(t), "households": int(w.sum()),
        "pct_short": avg("pct_short"), "housing": avg("avg_housing"), "childcare": avg("avg_childcare"),
        "food": avg("avg_food"), "median_income": avg("median_income"), "healthcare": avg("avg_healthcare"),
        "transp": avg("avg_transp"), "kids_under6": avg("pct_with_kids_under6"),
        "burden_housing": avg("burden_housing"), "burden_childcare": avg("burden_childcare"),
        "burden50": avg("pct_housing_burden50"),
    }, ids


def rental_flags(rentals, budget_rent, now=None, new_days=14):
    if rentals is None or rentals.empty:
        return rentals
    now = now or datetime.now()
    r = rentals.copy()
    r["within_budget"] = r["price"] <= budget_rent
    if "listed" in r:
        r["days_listed"] = (now - r["listed"]).dt.days
        r["is_new"] = r["days_listed"] <= new_days
    else:
        r["days_listed"], r["is_new"] = np.nan, False
    return r


def zori_latest(zori):
    """Latest rent index and 1-year change per ZIP."""
    if zori is None or zori.empty:
        return pd.DataFrame()
    dates = sorted(c for c in zori.columns if c[:2] in ("19", "20"))
    last = dates[-1]
    prev = dates[-13] if len(dates) >= 13 else dates[0]
    z = zori[["zip", "city"] + dates].copy() if "city" in zori else zori[["zip"] + dates].copy()
    z["rent"] = z[last]
    z["change_1y"] = z[last] / z[prev] - 1
    z["as_of"] = last
    return z.drop(columns=dates)


def within(points, targets, mi=0.25):
    """Share of `points` within `mi` miles of any of `targets` (e.g. rentals near a transit stop)."""
    if points is None or targets is None or points.empty or targets.empty:
        return float("nan")
    d = miles(points["lat"].values[:, None], points["lng"].values[:, None],
              targets["lat"].values[None, :], targets["lng"].values[None, :])
    return float((d.min(axis=1) <= mi).mean())
