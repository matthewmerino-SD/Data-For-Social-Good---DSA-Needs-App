"""Resource Finder: one map per cost type in the living budget (food, housing, childcare, healthcare,
transportation), chosen from a dropdown. Food connects restaurants' leftovers with need hot spots."""

import html
from dataclasses import dataclass
from datetime import datetime, timedelta

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from src import resources as R
from src.charts import _layout
from src.colors import PALETTE, classify
from src.state import require_data

data = require_data()
ss = st.session_state
NOBAR = {"displayModeBar": False}
ESRI = "Tiles &copy; Esri"
BASEMAPS = {
    "Streets": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}", ESRI),
    "Light gray": ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", ESRI),
    "Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", ESRI),
}
OSM_CREDIT = 'Places &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
RENT_COLORS = ["#eff3ff", "#bdd7e7", "#6baed6", "#3182bd", "#08519c"]
SHADES = {  # label -> tract column (None = special)
    "None": None, "Households below budget": "pct_short", "Hidden need": "pct_hidden",
    "Families with kids under 6": "pct_with_kids_under6", "Severe rent burden (rent over 50% of income)":
        "pct_housing_burden50", "Rent by ZIP": None,
}


@dataclass(frozen=True)
class Topic:
    key: str
    label: str
    emoji: str
    accent: str
    grad: str
    title: str
    lead: str
    layers: tuple
    default: tuple
    shade: str


TOPICS = {t.key: t for t in [
    Topic("food", "Food", "🍽️", "#1a9850", "#0b3d2e 0%,#145c43 55%,#1f7a58 100%",
          "Get leftover food to the people who need it.",
          "Restaurants post extra meals, the map shows where need is concentrated, and volunteers pick the closest "
          "match. Pantries, meal sites and SNAP stores sit on the same map.",
          ("leftovers", "hotspots", "meals", "snap", "restaurants"), ("leftovers", "hotspots", "meals"),
          "Households below budget"),
    Topic("housing", "Housing", "🏠", "#1f6fb2", "#0d2440 0%,#143a63 55%,#1b4f86 100%",
          "Find housing a basic budget can actually afford.",
          "Rent is the biggest cost in the living budget. See every income-restricted apartment building, typical "
          "rent by ZIP, where rent takes over half of income, and (with a listings key) newly listed rentals.",
          ("affordable", "rentals", "transit", "hotspots"), ("affordable", "rentals"),
          "Severe rent burden (rent over 50% of income)"),
    Topic("childcare", "Childcare", "🧸", "#7b4fb3", "#2a1747 0%,#432672 55%,#5c3796 100%",
          "See where childcare is, and where young families are.",
          "Licensed childcare centers sized by how many children they can take, over the share of families "
          "with kids under 6.",
          ("childcare", "transit"), ("childcare",), "Families with kids under 6"),
    Topic("healthcare", "Healthcare", "🩺", "#b8860b", "#3d2c00 0%,#6b4d00 55%,#8f6800 100%",
          "Low-cost care, close to the people who need it.",
          "Community health centers charge on a sliding scale by income. The map shows how close they are to "
          "households below budget and to need hot spots.",
          ("clinics", "transit", "hotspots"), ("clinics", "hotspots"), "Households below budget"),
    Topic("transport", "Transportation", "🚌", "#37474f", "#1c2529 0%,#2f3d43 55%,#455a64 100%",
          "How far is the bus from the help?",
          "Transit stops next to the places people need to reach: meal sites, clinics and childcare.",
          ("transit", "meals", "clinics", "childcare"), ("transit", "meals", "clinics"), "Households below budget"),
    Topic("all", "All resources", "🗺️", "#0f766e", "#073b37 0%,#0b5750 55%,#0f766e 100%",
          "Every resource on one map.",
          "Leftover food, need hot spots, pantries, SNAP stores, affordable housing, childcare, clinics and transit "
          "together.",
          ("leftovers", "hotspots", "meals", "snap", "affordable", "childcare", "clinics", "transit", "rentals",
           "restaurants"),
          ("leftovers", "hotspots", "meals", "childcare", "clinics"), "Households below budget"),
]}


def esc(x):
    return html.escape(str(x)) if x is not None and x == x else ""


def money(v):
    return f"${v:,.0f}" if v is not None and v == v else "n/a"


def pct(v):
    return f"{v:.0%}" if v is not None and v == v else "n/a"


# ------------------------------------------------------------------ cost type (picked in the sidebar menu)
tk = ss.get("rf_topic", "food")
tk = tk if tk in TOPICS else "food"
T = TOPICS[tk]

st.html(f"""<style>
.rf-hero {{background:linear-gradient(135deg,{T.grad}); color:#fff; border-radius:20px;
  padding:24px 30px 22px; box-shadow:0 10px 30px rgba(0,0,0,.18);}}
.rf-eyebrow {{font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:rgba(255,255,255,.72); font-weight:700;}}
.rf-hero h1 {{font-size:clamp(1.7rem,2.6vw,2.4rem); line-height:1.1; margin:.3rem 0 .5rem; color:#fff; font-weight:800;}}
.rf-hero p {{color:rgba(255,255,255,.85); font-size:1.02rem; line-height:1.5; margin:0 0 18px; max-width:62rem;}}
.rf-stats {{display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:12px;}}
.rf-stat {{background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.16); border-radius:14px; padding:12px 14px;}}
.rf-stat .n {{font-size:clamp(1.6rem,2.4vw,2.3rem); font-weight:800; line-height:1; white-space:nowrap;}}
.rf-stat .l {{font-size:.86rem; line-height:1.3; color:rgba(255,255,255,.85); margin-top:6px;}}
.rf-demo {{display:inline-block; background:#ffd27a; color:#3d2a00; font-size:.7rem; font-weight:800; border-radius:999px;
  padding:1px 8px; margin-left:6px; vertical-align:middle; letter-spacing:.04em;}}
.rf-card {{border:1px solid #e3e8ef; border-top:4px solid {T.accent}; border-radius:14px; padding:14px 16px; background:#fff;}}
.rf-card h4 {{margin:0 0 4px; font-size:1.1rem; color:#1f2328;}}
.rf-card .k {{font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; font-weight:800;}}
.rf-card .row {{display:flex; justify-content:space-between; gap:10px; font-size:.92rem; padding:5px 0;
  border-bottom:1px solid #f0f2f5;}}
.rf-card .row span:last-child {{font-weight:700; text-align:right;}}
.rf-card .sub {{font-size:.9rem; color:#5b6470; margin:2px 0 8px;}}
.rf-card ul {{margin:4px 0 0 0; padding-left:18px; font-size:.92rem;}}
.rf-legend {{display:flex; flex-wrap:wrap; gap:6px 16px; font-size:.85rem; color:#3d4651; margin-top:4px;}}
.rf-legend span.d {{display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:5px;
  vertical-align:-1px; border:1px solid rgba(0,0,0,.15);}}
.rf-note {{background:#f6f8fb; border-left:4px solid {T.accent}; border-radius:6px; padding:12px 16px; color:#3d4651;
  font-size:.93rem; line-height:1.55;}}
@media (max-width: 1000px) {{.rf-stats {{grid-template-columns:repeat(2,minmax(0,1fr));}}}}
</style>""")

# ------------------------------------------------------------------ data
area = R.AREAS[ss.get("rf_area", R.DEFAULT_AREA)]
D = R.load(area.key)
SOURCES = ["restaurants", "meals", "snap", "childcare", "encampments", "zori", "rentals", "clinics", "transit",
           "affordable"]
have = {k: D[k] is not None for k in SOURCES}
LAYER_SOURCE = {"leftovers": "restaurants", "restaurants": "restaurants", "hotspots": "encampments", "meals": "meals",
                "snap": "snap", "childcare": "childcare", "rentals": "rentals", "clinics": "clinics",
                "transit": "transit", "affordable": "affordable"}

if not any(have.values()):
    st.markdown(f"""<div class="rf-note"><b>The map data for {area.name} hasn't been downloaded yet.</b><br>
    Double-click <code>fetch_resources.bat</code> in the app folder (or run <code>python scripts/fetch_resources.py</code>).
    It takes a few minutes. Then refresh this page.</div>""", unsafe_allow_html=True)
    st.stop()

budget, area_tracts = R.area_budget(data.tract, data.tract_geo, area)
now = datetime.now()
enc = D["encampments"]
enc_now = enc["date"].max() if enc is not None else None
meals, clinics, transit, cc, snap = D["meals"], D["clinics"], D["transit"], D["childcare"], D["snap"]
aff = D["affordable"]
rent_budget = budget.get("housing", float("nan"))
zori = R.zori_latest(D["zori"])
zori_area = zori[zori["zip"].isin(area.zips)] if not zori.empty else zori

# ------------------------------------------------------------------ controls
layer_opts = [k for k in T.layers if have[LAYER_SOURCE[k]]]
c1, c2 = st.columns([3.2, 1.3], vertical_alignment="bottom")
with c1:
    shown = st.pills("Show on map", layer_opts, selection_mode="multi", key=f"rf_layers_{tk}",
                     default=[k for k in T.default if k in layer_opts] or layer_opts[:1], format_func=lambda k: R.LAYER[k].chip,
                     help="Each color is one kind of place. Click a dot on the map for details.") or []
with c2:
    shade_opts = [s for s in SHADES if s != "Rent by ZIP" or (have["zori"] and D["zcta"])]
    shade = st.selectbox("Background shading", shade_opts, key=f"rf_shade_{tk}",
                         index=shade_opts.index(T.shade) if T.shade in shade_opts else 1,
                         help="Shade neighborhoods by living-budget data, or ZIP codes by typical rent.")

days, style, show_demo = 90, "Circles", True
max_rent, beds_min, new_only = rent_budget, 0, False
cols = st.columns([1.1, 1.1, 1.2, 1], vertical_alignment="bottom")
with cols[-1]:
    basemap = st.selectbox("Map type", list(BASEMAPS), key="rf_basemap")
if tk in ("food", "all", "healthcare", "housing") and have["encampments"]:
    with cols[0]:
        days = st.selectbox("Hot spot period", [30, 90, 365], index=1, key="rf_days",
                            format_func=lambda d: f"Last {d} days" if d < 365 else "Last 12 months",
                            help="Encampment reports in this window are grouped into ~200 m hot spots.")
if tk in ("food", "all"):
    with cols[1]:
        style = st.selectbox("Hot spot style", ["Circles", "Heat map"], key="rf_style")
    with cols[2]:
        show_demo = st.toggle("Demo posts", value=True, key="rf_demo",
                              help="No public feed of restaurant leftovers exists yet. Demo posts on real restaurants "
                                   "show how the tool works; posts made in the app are always shown.")
if tk == "housing" and have["rentals"]:
    hi = int(max(D["rentals"]["price"].max(), rent_budget if rent_budget == rent_budget else 0)) + 100
    with cols[1]:
        max_rent = st.slider("Max rent", 500, hi, int(rent_budget) if rent_budget == rent_budget else hi, step=50,
                             key="rf_maxrent", format="$%d",
                             help="Starts at the average housing cost in the living budget for this area.")
    with cols[2]:
        beds_min = st.selectbox("Bedrooms", [0, 1, 2, 3], key="rf_beds", format_func=lambda b: "Any" if b == 0 else f"{b}+")
        new_only = st.toggle("Only listed in the last 14 days", key="rf_new")

# ------------------------------------------------------------------ derived layers
spots = R.hotspots(enc, days, now=enc_now)
posts = R.all_posts(area, D["restaurants"], now, include_demo=show_demo) if have["restaurants"] else pd.DataFrame()
if not posts.empty:
    posts = posts[~posts["post_id"].isin(ss.get("rf_claimed", set()))]
matches = R.match(posts, spots, meals)
rentals = R.rental_flags(D["rentals"], max_rent, now)
if rentals is not None:
    rentals = rentals[(rentals["beds"].fillna(0) >= beds_min)]
    if new_only:
        rentals = rentals[rentals["is_new"]]

# ------------------------------------------------------------------ hero
n_reports = int((enc["date"] >= enc_now - timedelta(days=days)).sum()) if enc is not None else 0
period = f"last {days} days" if days < 365 else "last 12 months"
cnt = lambda df: len(df) if df is not None else 0  # noqa: E731
if tk == "food":
    stats = [
        (f"{int(posts['portions'].sum()):,}" if not posts.empty else "0",
         f"leftover meals posted today at {posts['restaurant_id'].nunique() if not posts.empty else 0} restaurants"
         + (' <span class="rf-demo">DEMO</span>' if show_demo else "")),
        (f"{len(spots)}", f"need hot spots from {n_reports:,} encampment reports ({period})"),
        (f"{cnt(meals)}", "pantries, meal sites and shelters mapped"),
        (f"{cnt(snap)}", "stores that accept SNAP / CalFresh"),
        (money(budget.get("food")), "monthly food cost in the living budget here"),
    ]
elif tk == "housing":
    ok = rentals[rentals["within_budget"]] if rentals is not None else None
    li_units = float(aff["low_income_units"].sum()) if aff is not None else float("nan")
    short_hh = budget.get("households", 0) * budget.get("pct_short", 0)
    stats = [
        (f"{cnt(aff)}", "income-restricted apartment buildings (tax-credit, public housing, HUD-assisted)"),
        (f"{li_units:,.0f}" if li_units == li_units else "n/a", "affordable units in them"),
        (f"{li_units / short_hh * 100:.0f}" if short_hh and li_units == li_units else "n/a",
         "affordable units for every 100 households here that can't cover their budget"),
        (money(zori_area["rent"].median()) if not zori_area.empty else "n/a",
         f"typical asking rent in these ZIPs, vs. {money(rent_budget)} in the living budget"),
        (pct(budget.get("burden50")), "of households would pay over half their income in rent"),
    ]
    if ok is not None:
        stats[-1] = (f"{len(ok)}", "listed rentals at or under your max rent")
elif tk == "childcare":
    stats = [
        (f"{cnt(cc)}", "licensed childcare centers"),
        (f"{cc['capacity'].sum():,.0f}" if cc is not None else "n/a", "licensed childcare spots"),
        (pct(budget.get("kids_under6")), "of households have a child under 6"),
        (pct(budget.get("burden_childcare")), "median share of income childcare would take, for families paying it"),
        (money(budget.get("childcare")), "average monthly childcare cost per household in the budget"),
    ]
elif tk == "healthcare":
    stats = [
        (f"{cnt(clinics)}", "community health center sites (sliding-scale fees)"),
        (pct(R.within(spots, clinics, 0.5)), "of need hot spots within a 10-minute walk of a clinic"),
        (pct(budget.get("pct_short")), "of households here can't cover a basic budget"),
        (money(budget.get("healthcare")), "monthly healthcare cost in the living budget here"),
        (money(budget.get("median_income")), "median household income here (yearly)"),
    ]
elif tk == "transport":
    stats = [
        (f"{cnt(transit):,}", "bus and trolley stops"),
        (f"{int(transit['station'].sum()) if transit is not None else 0}", "stations and transit centers"),
        (pct(R.within(meals, transit, 0.25)), "of meal sites within a 5-minute walk of a stop"),
        (pct(R.within(clinics, transit, 0.25)), "of clinics within a 5-minute walk of a stop"),
        (money(budget.get("transp")), "monthly transportation cost in the living budget here"),
    ]
else:
    stats = [
        (f"{int(posts['portions'].sum()):,}" if not posts.empty else "0", "leftover meals posted today"
         + (' <span class="rf-demo">DEMO</span>' if show_demo else "")),
        (f"{len(spots)}", f"need hot spots ({period})"),
        (f"{cnt(meals) + cnt(clinics) + cnt(cc)}", "pantries, clinics and childcare centers"),
        (pct(budget.get("pct_short")), f"of households can't cover a basic budget ({budget.get('households', 0):,})"),
        (money(budget.get("housing")), "monthly housing cost in the living budget here"),
    ]
cards = "".join(f'<div class="rf-stat"><div class="n">{n}</div><div class="l">{l}</div></div>' for n, l in stats)
st.html(f"""<div class="rf-hero"><div class="rf-eyebrow">{T.emoji} Resource Finder · {esc(T.label)} · {esc(area.name)}</div>
<h1>{T.title}</h1><p>{T.lead}</p><div class="rf-stats">{cards}</div></div>""")

# ------------------------------------------------------------------ map
tiles, attr = BASEMAPS[basemap]
m = folium.Map(location=list(area.center), zoom_start=15, tiles=tiles, attr=f"{attr} | {OSM_CREDIT}",
               control_scale=True)
points = []

col = SHADES.get(shade)
if col and col in data.tract:
    cls = classify(data.tract[col])
    feats = []
    for f in data.tract_geo["features"]:
        tid = f["properties"]["id"]
        if tid not in area_tracts or tid not in data.tract.index:
            continue
        v, c = data.tract.at[tid, col], cls.get(tid)
        feats.append({"type": "Feature", "geometry": f["geometry"], "properties": {
            "color": PALETTE[int(c)] if c == c else "#d9d9d9",
            "label": f"{data.tract.at[tid, 'name']}: {pct(v)} {shade.split(' (')[0].lower()}"}})
    if feats:
        folium.GeoJson({"type": "FeatureCollection", "features": feats}, name="Shading",
                       style_function=lambda f: {"fillColor": f["properties"]["color"], "color": "#9a7b6a",
                                                 "weight": 0.6, "fillOpacity": 0.38},
                       tooltip=folium.GeoJsonTooltip(fields=["label"], labels=False)).add_to(m)
elif shade == "Rent by ZIP":
    z = zori.set_index("zip")
    feats = [f for f in D["zcta"]["features"] if f["properties"]["zip"] in z.index]
    vals = pd.Series({f["properties"]["zip"]: z.at[f["properties"]["zip"], "rent"] for f in feats})
    rc = classify(vals)
    for f in feats:
        zp = f["properties"]["zip"]
        f["properties"]["color"] = RENT_COLORS[int(rc[zp])] if rc[zp] == rc[zp] else "#d9d9d9"
        f["properties"]["label"] = (f"ZIP {zp}: typical rent {money(z.at[zp, 'rent'])}/mo "
                                    f"({z.at[zp, 'change_1y']:+.1%} in a year)")
    if feats:
        folium.GeoJson({"type": "FeatureCollection", "features": feats}, name="Rent",
                       style_function=lambda f: {"fillColor": f["properties"]["color"], "color": "#3182bd",
                                                 "weight": 1.2, "fillOpacity": 0.35},
                       tooltip=folium.GeoJsonTooltip(fields=["label"], labels=False)).add_to(m)

if "hotspots" in shown and len(spots):
    if style == "Heat map":
        e = enc[enc["date"] >= enc_now - timedelta(days=days)]
        HeatMap(e[["lat", "lng"]].values.tolist(), radius=16, blur=20, min_opacity=0.25,
                gradient={0.3: "#fdbb84", 0.6: "#ef6548", 0.85: "#d7301f", 1: "#7f0000"}).add_to(m)
    else:
        for _, s in spots.iterrows():
            folium.Circle([s["lat"], s["lng"]], radius=35 + 95 * s["intensity"], color="#b3001b", weight=1,
                          fill=True, fill_color=R.LAYER["hotspots"].color, fill_opacity=0.25 + 0.45 * s["intensity"],
                          tooltip=f"Need hot spot: {s['reports']} reports, latest {s['last']:%b %d}").add_to(m)
    for _, s in spots.iterrows():
        points.append((s["lat"], s["lng"], "hotspot", s["id"]))


def dot(lat, lng, color, radius, tip, kind, pid, outline="#ffffff", weight=1.5):
    folium.CircleMarker([lat, lng], radius=radius, color=outline, weight=weight, fill=True, fill_color=color,
                        fill_opacity=0.95, tooltip=tip).add_to(m)
    points.append((lat, lng, kind, pid))


if "affordable" in shown and aff is not None:
    for _, r in aff.iterrows():
        u = r["low_income_units"] if r["low_income_units"] == r["low_income_units"] else 0
        dot(r["lat"], r["lng"], R.LAYER["affordable"].color, 5 + min(u, 300) / 30,
            f"<b>{esc(r['name'])}</b><br>{esc(r['kind'])} · {u:,.0f} affordable units", "affordable", r["id"],
            outline="#ffffff")
if "transit" in shown and transit is not None:
    for _, r in transit.iterrows():
        dot(r["lat"], r["lng"], R.LAYER["transit"].color, 6 if r["station"] else 3,
            f"<b>{esc(r['name'])}</b><br>{'Station · ' if r['station'] else ''}{esc(r['kind'])}", "transit", r["id"],
            weight=1)
if "restaurants" in shown and have["restaurants"]:
    posting = set(posts["restaurant_id"]) if not posts.empty else set()
    for _, r in D["restaurants"][~D["restaurants"]["id"].isin(posting)].iterrows():
        dot(r["lat"], r["lng"], R.LAYER["restaurants"].color, 4, esc(r["name"]), "restaurant", r["id"], weight=1)
if "snap" in shown and snap is not None:
    for _, r in snap.iterrows():
        dot(r["lat"], r["lng"], R.LAYER["snap"].color, 5, f"<b>{esc(r['name'])}</b><br>Accepts SNAP / EBT · {esc(r['kind'])}",
            "snap", r["id"])
if "childcare" in shown and cc is not None:
    for _, r in cc.iterrows():
        dot(r["lat"], r["lng"], R.LAYER["childcare"].color, 5 + min(r["capacity"] or 0, 150) / 25,
            f"<b>{esc(r['name'])}</b><br>Licensed for {r['capacity']:.0f} children", "childcare", r["id"])
if "clinics" in shown and clinics is not None:
    for _, r in clinics.iterrows():
        dot(r["lat"], r["lng"], R.LAYER["clinics"].color, 8, f"<b>{esc(r['name'])}</b><br>{esc(r.get('operator'))}",
            "clinic", r["id"], outline="#6b4d00")
if "rentals" in shown and rentals is not None:
    for _, r in rentals.iterrows():
        good = bool(r["within_budget"])
        tag = ("New · " if r["is_new"] else "") + ("within max rent" if good else "above max rent")
        dot(r["lat"], r["lng"], R.LAYER["rentals"].color if good else "#9ecae1", 7 if r["is_new"] else 5,
            f"<b>{money(r['price'])}/mo</b> · {r['beds']:.0f} bd<br>{esc(r['address'])}<br>{tag}", "rental", r["id"],
            outline="#08306b" if r["is_new"] and good else "#ffffff", weight=2.5 if r["is_new"] and good else 1.5)
if "meals" in shown and meals is not None:
    for _, r in meals.iterrows():
        dot(r["lat"], r["lng"], R.LAYER["meals"].color, 8,
            f"<b>{esc(r['name'])}</b><br>{esc(r['kind']).replace('_', ' ').title()}", "meal", r["id"], outline="#7a4500")
if "leftovers" in shown and not posts.empty:
    for _, p in posts.iterrows():
        demo = " (demo)" if p["source"] == "Demo" else ""
        dot(p["lat"], p["lng"], R.LAYER["leftovers"].color, 7 + min(p["portions"], 40) / 6,
            f"<b>{esc(p['name'])}</b>{demo}<br>{p['portions']} portions · {esc(p['food'])}<br>Pickup {esc(p['pickup'])}",
            "leftover", p["post_id"], outline="#0b3d2e", weight=2)

m.fit_bounds(area.bounds)


def stabilize_ids(element, counter=None):
    """Fixed layer ids so the map doesn't redraw and re-zoom on every rerun."""
    counter = counter if counter is not None else [0]
    children = getattr(element, "_children", None)
    if not isinstance(children, dict):
        return
    for child in children.values():
        counter[0] += 1
        child._id = f"f{counter[0]}"
        stabilize_ids(child, counter)


m._id = "rfmap"
stabilize_ids(m)

left, right = st.columns([3, 1.15], gap="medium")
with left:
    key = (f"rf-{tk}-{area.key}-{'-'.join(sorted(shown))}-{shade}-{days}-{style}-{show_demo}-{basemap}-{len(posts)}"
           f"-{max_rent}-{beds_min}-{new_only}")
    out = st_folium(m, key=key, height=560, use_container_width=True, returned_objects=["last_object_clicked"])
    legend = "".join(f'<span><span class="d" style="background:{R.LAYER[k].color}"></span>{R.LAYER[k].label}</span>'
                     for k in shown)
    if col:
        legend += f'<span style="color:#5b6470">Shading: {shade.lower()}, light to dark red</span>'
    elif shade == "Rent by ZIP":
        legend += '<span style="color:#5b6470">Shading: typical rent by ZIP, light to dark blue</span>'
    st.html(f'<div class="rf-legend">{legend}</div>')

# ------------------------------------------------------------------ details panel
clicked = (out or {}).get("last_object_clicked") or {}
sel = None
if clicked.get("lat") is not None and points:
    best = min(points, key=lambda p: (p[0] - clicked["lat"]) ** 2 + (p[1] - clicked["lng"]) ** 2)
    if (best[0] - clicked["lat"]) ** 2 + (best[1] - clicked["lng"]) ** 2 < 1e-7:
        sel = best


def card(kind_label, color, title, sub, rows, extra=""):
    rr = "".join(f'<div class="row"><span>{k}</span><span>{v}</span></div>' for k, v in rows)
    return (f'<div class="rf-card"><div class="k" style="color:{color}">{kind_label}</div><h4>{title}</h4>'
            f'<div class="sub">{sub}</div>{rr}{extra}</div>')


def near_list(df, lat, lng, title, fmt, n=3):
    nn = R.nearest(df, lat, lng, n)
    if nn.empty:
        return ""
    items = "".join(f"<li>{fmt(r)}</li>" for _, r in nn.iterrows())
    return f'<div class="sub" style="margin-top:10px"><b>{title}</b></div><ul>{items}</ul>'


walk = lambda r: f"{R.walk_minutes(r['mi']):.0f} min walk"  # noqa: E731
with right:
    if sel is None:
        tips = {
            "food": "Click a green dot to see the food, pickup time and the nearest need hot spots.",
            "housing": "Click a rental to compare it with the living budget and see the nearest stops.",
            "childcare": "Click a center to see its capacity and what childcare costs in the budget here.",
            "healthcare": "Click a clinic to see contact details and the nearest stops.",
            "transport": "Click a stop to see which places are within a short walk.",
            "all": "Click any dot for details and the nearest matches.",
        }
        extra = ""
        if tk in ("food", "all") and not matches.empty:
            items = "".join(f"<li><b>{esc(r['name'])}</b>: {r['portions']} portions, "
                            f"{r.get('hotspot_walk', 0)} min walk to a hot spot</li>" for _, r in matches.head(4).iterrows())
            extra = f'<div class="sub" style="margin-top:10px"><b>Biggest posts right now</b></div><ul>{items}</ul>'
        st.html(card("Start here", T.accent, "Click any dot", tips[tk], [], extra))
    else:
        lat, lng, kind, pid = sel
        if kind == "leftover":
            p = posts.set_index("post_id").loc[pid]
            extra = near_list(spots, lat, lng, "Nearest need hot spots", lambda r: f"{walk(r)} · {r['reports']} reports")
            extra += near_list(meals, lat, lng, "Nearest meal site", lambda r: f"{esc(r['name'])} · {walk(r)}", 1)
            st.html(card("Leftover food" + (" · demo" if p["source"] == "Demo" else ""), R.LAYER["leftovers"].color,
                         esc(p["name"]), esc(p.get("address", "")),
                         [("Food", esc(p["food"])), ("Portions", p["portions"]), ("Pickup", esc(p["pickup"])),
                          ("Posted", f"{p['posted_hours_ago']} h ago")], extra))
            if st.button("Mark as picked up", key=f"claim-{pid}", type="primary", use_container_width=True):
                if p["source"] == "Demo":
                    ss.setdefault("rf_claimed", set()).add(pid)
                else:
                    R.set_post_status(pid, "Picked up")
                st.rerun()
        elif kind == "hotspot":
            s = spots.set_index("id").loc[pid]
            extra = near_list(posts, lat, lng, "Closest leftover food",
                              lambda r: f"<b>{esc(r['name'])}</b>: {r['portions']} portions, {walk(r)}")
            extra += near_list(clinics, lat, lng, "Closest clinic", lambda r: f"{esc(r['name'])} · {walk(r)}", 1)
            st.html(card("Need hot spot", R.LAYER["hotspots"].color, f"{s['reports']} reports",
                         "Encampment reports to Get It Done within about 200 m, grouped.",
                         [("Period", period.capitalize()), ("Most recent report", f"{s['last']:%b %d, %Y}")], extra))
        else:
            layer = {"meal": "meals", "rental": "rentals", "restaurant": "restaurants", "clinic": "clinics"}.get(kind, kind)
            src = {"meal": meals, "snap": snap, "childcare": cc, "rental": rentals, "restaurant": D["restaurants"],
                   "clinic": clinics, "transit": transit, "affordable": aff}[kind]
            r = src.set_index("id").loc[pid]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            rows, extra = [], ""
            stops = lambda: near_list(transit, lat, lng, "Nearest transit stops",  # noqa: E731
                                      lambda t: f"{esc(t['name'])} · {walk(t)}", 2)
            if kind == "meal":
                rows = [("Type", esc(r["kind"]).replace("_", " ").title()), ("Hours", esc(r.get("hours")) or "not listed"),
                        ("Phone", esc(r.get("phone")) or "not listed")]
                extra = stops()
            elif kind == "childcare":
                rows = [("Licensed spots", f"{r['capacity']:.0f}"), ("Phone", esc(r.get("phone"))),
                        ("Avg. childcare cost per household here", f"{money(budget.get('childcare'))}/mo")]
                extra = stops()
            elif kind == "snap":
                rows = [("Store type", esc(r["kind"])), ("Food budget here", f"{money(budget.get('food'))}/mo")]
            elif kind == "rental":
                dl = r["days_listed"]
                rows = [("Rent", f"{money(r['price'])}/mo"), ("Bedrooms", f"{r['beds']:.0f}"),
                        ("Listed", "n/a" if dl != dl else "today" if dl < 1 else f"{dl:.0f} day{'s' if dl >= 2 else ''} ago"),
                        ("Avg. housing in living budget", f"{money(rent_budget)}/mo")]
                extra = stops()
            elif kind == "affordable":
                num = lambda v, f="{:,.0f}": f.format(v) if v == v else "n/a"  # noqa: E731
                rows = [("Program", esc(r["kind"])), ("Affordable units", num(r["low_income_units"])),
                        ("Total units", num(r["units"])), ("Opened", num(r["year"], "{:.0f}")),
                        ("Serves", esc(r.get("serves")) or "General")]
                extra = stops()
            elif kind == "clinic":
                rows = [("Run by", esc(r.get("operator")) or "n/a"), ("Phone", esc(r.get("phone")) or "not listed"),
                        ("Healthcare in living budget", f"{money(budget.get('healthcare'))}/mo")]
                extra = stops()
            elif kind == "transit":
                rows = [("Agency", esc(r["kind"])), ("Wheelchair boarding", "Yes" if r["wheelchair"] else "Not listed")]
                for df, t in [(meals, "Meal sites"), (clinics, "Clinics"), (cc, "Childcare")]:
                    extra += near_list(df, lat, lng, f"Nearest {t.lower()}", lambda x: f"{esc(x['name'])} · {walk(x)}", 1)
            elif kind == "restaurant":
                rows = [("Cuisine", esc(r.get("cuisine")).replace(";", ", ") or "not listed"),
                        ("Hours", esc(r.get("hours")) or "not listed")]
            st.html(card(R.LAYER[layer].label, R.LAYER[layer].color, esc(r.get("name", r.get("address", ""))),
                         esc(r.get("address", "")), rows, extra))


# ------------------------------------------------------------------ tabs per cost type
def table(df, colmap, height=320, **kw):
    """Short tables show every row (no inner scroll); text columns get a fixed width so the table never
    needs a sideways scroll bar."""
    d = df[[c for c in colmap if c in df]].rename(columns=colmap)
    long = [c for c in d.columns if d[c].dtype == object and d[c].astype(str).str.len().max() > 28]
    cfg = {c: st.column_config.Column(c, width="medium" if c in long else "small") for c in d.columns}
    cfg.update(kw.pop("column_config", {}))
    fit = 38 + 35 * len(d) + 2
    st.dataframe(d, hide_index=True, use_container_width=True, height=fit if len(d) <= 30 else max(height, 420),
                 column_config=cfg, **kw)


def hbar(labels, values, color, title, fmt=money, ref=None, ref_label=""):
    has_ref = ref is not None and ref == ref
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=color, text=[fmt(v) for v in values],
        # with a reference line, labels sit inside the bars so they can't collide with the line
        textposition="inside" if has_ref else "outside", insidetextanchor="end", cliponaxis=False,
        textfont=dict(color="#ffffff" if has_ref else "#3d4651"),
        hovertemplate="%{y}: %{text}<extra></extra>"))
    top = max(list(values) + ([ref] if has_ref else []))
    if has_ref:
        fig.add_vline(x=ref, line=dict(color="#b30000", dash="dot"))
        fig.add_annotation(x=ref, y=1, yref="paper", yanchor="bottom", text=ref_label, showarrow=False,
                           xanchor="right", font=dict(size=11, color="#b30000"))
    fig.update_layout(xaxis=dict(range=[0, top * 1.15], showticklabels=False, showgrid=False),
                      yaxis=dict(autorange="reversed"), showlegend=False)
    st.plotly_chart(_layout(fig, height=90 + 40 * len(labels), title=dict(text=title)),
                    use_container_width=True, config=NOBAR)


def about(*parts):
    text = {
        "food": "<b>Leftover food.</b> Restaurant, cafe and bakery locations are real (OpenStreetMap). No public feed of "
                "leftover food exists, so with demo posts on, about 30% of restaurants get a sample post each day, marked "
                "<i>demo</i> everywhere. Posts made in the <i>Post leftovers</i> tab are real and saved on this computer. "
                "Pantries and meal sites come from OpenStreetMap, which is incomplete; add missing providers to "
                "<code>data/resources/downtown/meal_sites_extra.csv</code> (name, address, lat, lng). 211 San Diego "
                "keeps the fullest list. "
                "SNAP stores: USDA SNAP Retailer Locator.",
        "hotspots": "<b>Need hot spots.</b> Encampment reports to the City of San Diego's Get It Done app (open data), "
                    "grouped into cells about 200 m across; a hot spot needs at least 3 reports in the period. Reports "
                    "show where people called the City, not a full count, and individual reports are never shown.",
        "affordable": "<b>Affordable housing.</b> HUD's databases of tax-credit (LIHTC), public housing and HUD-assisted "
                      "properties. Units are income-restricted (usually for households under 60% to 80% of area median "
                      "income) and often have waitlists; listing here doesn't mean a unit is open. A building in more "
                      "than one program appears once.",
        "housing": "<b>Rent.</b> Typical asking rent by ZIP is the Zillow Observed Rent Index. Rental listings come from "
                   "RentCast. The living budget's housing cost is an average across all household sizes, so compare a "
                   "listing with the budget for a household that fits it.",
        "childcare": "<b>Childcare.</b> Licensed centers from SANDAG / CA Community Care Licensing; family childcare homes "
                     "are left out for privacy. Capacity is licensed spots, not open spots.",
        "healthcare": "<b>Clinics.</b> HRSA community health center sites, which must serve everyone and charge on a "
                      "sliding scale by income.",
        "transport": "<b>Transit.</b> SANDAG regional GTFS stops (MTS and NCTD). Walking times assume 3 mph on city streets.",
        "shading": "<b>Shading.</b> Living-budget measures for census tracts in the area: households below budget, hidden "
                   "need (below budget but above 225% of the poverty line), families with kids under 6, and severe rent "
                   "burden.",
    }
    when = max(D["meta"].get("fetched", {}).values(), default="unknown")
    body = "<br><br>".join(text[p] for p in parts + ("shading",))
    st.markdown(f'<div class="rf-note">{body}<br><br>Data downloaded {esc(when)}. Rerun <code>fetch_resources.bat</code> '
                f'to refresh.</div>', unsafe_allow_html=True)


def rentcast_howto():
    st.markdown("""<div class="rf-note"><b>Live rental listings need a RentCast key.</b> Zillow and Redfin don't allow
    automated downloads, so this uses RentCast's free tier (about 50 lookups a month; one refresh uses one).<br>
    1. Sign up at rentcast.io and copy your API key.<br>
    2. Add <code>RENTCAST_API_KEY = "your key"</code> to <code>.streamlit/secrets.toml</code>.<br>
    3. Rerun <code>fetch_resources.bat</code> and refresh.<br>
    You'll then get every active listing nearby as blue dots, a max-rent slider that starts at the living budget,
    a bedroom filter and a "new in the last 14 days" toggle, plus the nearest transit stops for each listing.</div>""",
                unsafe_allow_html=True)


if tk == "food":
    t1, t2, t3, t4 = st.tabs(["Match leftovers to need", "Post leftovers", "SNAP stores", "About the data"])
    with t1:
        if matches.empty:
            st.info("No leftover posts right now. Post one in the next tab, or turn on demo posts.")
        else:
            st.caption("Every open post paired with the closest need hot spot and meal site, biggest posts first.")
            table(matches, {"name": "Restaurant", "food": "Food", "portions": "Portions", "pickup": "Pickup",
                            "hotspot_walk": "Walk to hot spot (min)", "hotspot_reports": "Hot spot reports",
                            "meal_site": "Nearest meal site", "source": "Source"}, min(420, 38 + 35 * len(matches)))
    with t2:
        if not have["restaurants"]:
            st.info("Restaurant locations haven't been downloaded yet.")
        else:
            st.caption("Posts are saved on this computer (data/app/leftover_posts.json) and show on the map until pickup ends.")
            rest = D["restaurants"].sort_values("name").set_index("id")
            with st.form("rf_post", clear_on_submit=True, border=True):
                a, b = st.columns(2)
                with a:
                    rid = st.selectbox("Restaurant", list(rest.index), format_func=lambda i: rest.at[i, "name"] + (
                        f" ({rest.at[i, 'address']})" if rest.at[i, "address"] == rest.at[i, "address"]
                        and rest.at[i, "address"] else ""))
                    food = st.text_input("What food?", placeholder="e.g., 12 chicken burritos, rice trays")
                    portions = st.number_input("Portions", 1, 500, 10)
                with b:
                    start = st.time_input("Pickup from", value=datetime.strptime("20:00", "%H:%M").time())
                    end = st.time_input("Pickup until", value=datetime.strptime("21:30", "%H:%M").time())
                    diet = st.multiselect("Notes", ["Vegetarian", "Vegan", "Halal", "Contains nuts", "Needs refrigeration"])
                    contact = st.text_input("Contact (optional)", placeholder="Name or phone for pickup")
                if st.form_submit_button("Post leftovers", type="primary"):
                    if not food.strip():
                        st.error("Add a short description of the food.")
                    else:
                        r = rest.loc[rid]
                        expires = datetime.combine(now.date(), end)
                        if expires < now:
                            expires += timedelta(days=1)
                        R.save_post({
                            "post_id": f"app-{int(now.timestamp())}", "area": area.key, "restaurant_id": rid,
                            "name": r["name"], "address": r["address"] if r["address"] == r["address"] else "",
                            "lat": float(r["lat"]), "lng": float(r["lng"]),
                            "food": food.strip() + (f" ({', '.join(diet)})" if diet else ""), "portions": int(portions),
                            "pickup": f"{start:%I:%M %p} to {end:%I:%M %p}".lower().replace(" 0", " ").lstrip("0"),
                            "contact": contact, "posted": now.isoformat(), "expires": expires.isoformat(),
                            "status": "Available"})
                        st.success("Posted. It's on the map now.")
                        st.rerun()
    with t3:
        if snap is None:
            st.info("SNAP stores haven't been downloaded yet.")
        else:
            kinds = snap["kind"].value_counts()
            rmp = snap[snap["kind"].str.contains("Restaurant Meals", case=False, na=False)]
            st.markdown(f"{len(snap)} stores accept SNAP / CalFresh here. The living budget's food cost here is about "
                        f"**{money(budget.get('food'))}/mo** per household."
                        + (f" **{len(rmp)} are restaurants in the Restaurant Meals Program**, where people who are "
                           f"homeless, elderly or disabled can buy hot meals with CalFresh." if len(rmp) else ""))
            hbar(list(kinds.index), list(kinds.values), R.LAYER["snap"].color, "SNAP stores by type", fmt=lambda v: f"{v:,.0f}")
    with t4:
        about("food", "hotspots")

elif tk == "housing":
    t0, t1, t2, t3 = st.tabs(["Affordable housing", "Listings", "Rent by ZIP vs. the budget", "About the data"])
    with t0:
        if aff is None:
            st.info("Affordable housing hasn't been downloaded yet. Run `fetch_resources.bat` to add it.")
        else:
            by = aff.groupby("kind").agg(n=("id", "size"), u=("low_income_units", "sum")).sort_values("u", ascending=False)
            st.markdown(f"**{len(aff)} buildings with {aff['low_income_units'].sum():,.0f} income-restricted units** in "
                        f"{area.name}. Affordable units usually have waitlists, so this shows where they are, not "
                        f"which are open; the operators listed are who to call.")
            hbar(list(by.index), list(by["u"]), R.LAYER["affordable"].color, "Affordable units by program",
                 fmt=lambda v: f"{v:,.0f}")
            a2 = aff.copy()
            if transit is not None:
                a2["near_stop_min"] = R.walk_minutes(R.miles(a2["lat"].values[:, None], a2["lng"].values[:, None],
                                                             transit["lat"].values[None, :],
                                                             transit["lng"].values[None, :]).min(axis=1)).round()
            table(a2.sort_values("low_income_units", ascending=False),
                  {"name": "Building", "kind": "Program", "low_income_units": "Affordable units", "units": "Total units",
                   "serves": "Serves", "address": "Address", "near_stop_min": "Walk to transit (min)"}, 420)
    with t1:
        if rentals is None:
            rentcast_howto()
        else:
            ok = rentals[rentals["within_budget"]]
            r2 = rentals.copy()
            r2["near_stop_min"] = (R.walk_minutes(R.miles(r2["lat"].values[:, None], r2["lng"].values[:, None],
                                                          transit["lat"].values[None, :], transit["lng"].values[None, :]
                                                          ).min(axis=1)).round() if transit is not None else float("nan"))
            st.markdown(f"**{len(rentals)} listings** match the filters · **{len(ok)}** at or under {money(max_rent)}/mo · "
                        f"**{int(ok['is_new'].sum())}** of those listed in the last 14 days.")
            table(r2.sort_values(["within_budget", "is_new", "price"], ascending=[False, False, True]),
                  {"address": "Address", "price": "Rent", "beds": "Beds", "baths": "Baths", "days_listed": "Days listed",
                   "near_stop_min": "Walk to transit (min)", "within_budget": "Within max rent"}, 380,
                  column_config={"Rent": st.column_config.NumberColumn(format="$%d")})
    with t2:
        if zori_area.empty:
            st.info("Rent by ZIP hasn't been downloaded yet.")
        else:
            zz = zori_area.sort_values("rent", ascending=False)
            labels = [f"{r.zip} {getattr(r, 'city', '')}".strip() for r in zz.itertuples()]
            hbar(labels, list(zz["rent"]), "#6baed6", f"Typical asking rent by ZIP (Zillow, {zz['as_of'].iloc[0]})",
                 ref=rent_budget, ref_label=f"Living budget housing {money(rent_budget)}")
            st.caption("Rent change over the past year: " + ", ".join(
                f"{r.zip} {r.change_1y:+.1%}" for r in zz.itertuples()))
    with t3:
        about("affordable", "housing", "transport")

elif tk == "childcare":
    t1, t2 = st.tabs(["Centers", "About the data"])
    with t1:
        if cc is None:
            st.info("Childcare centers haven't been downloaded yet.")
        else:
            st.markdown(f"{len(cc)} licensed centers with **{cc['capacity'].sum():,.0f} spots**. "
                        f"{pct(budget.get('kids_under6'))} of households here have a child under 6. For families that pay "
                        f"for childcare, the median cost takes **{pct(budget.get('burden_childcare'))} of income**; the "
                        f"federal affordability benchmark is 7%.")
            c2 = cc.copy()
            if transit is not None:
                c2["near_stop_min"] = R.walk_minutes(R.miles(c2["lat"].values[:, None], c2["lng"].values[:, None],
                                                             transit["lat"].values[None, :],
                                                             transit["lng"].values[None, :]).min(axis=1)).round()
            table(c2.sort_values("capacity", ascending=False),
                  {"name": "Center", "capacity": "Spots", "address": "Address", "phone": "Phone",
                   "near_stop_min": "Walk to transit (min)"}, 380)
    with t2:
        about("childcare", "transport")

elif tk == "healthcare":
    t1, t2 = st.tabs(["Clinics", "About the data"])
    with t1:
        if clinics is None:
            st.info("Clinic sites haven't been downloaded yet.")
        else:
            st.markdown(f"{len(clinics)} community health center sites. The living budget sets aside about "
                        f"**{money(budget.get('healthcare'))}/mo** for healthcare per household here.")
            c2 = clinics.copy()
            if len(spots):
                c2["hotspot_min"] = R.walk_minutes(R.miles(c2["lat"].values[:, None], c2["lng"].values[:, None],
                                                           spots["lat"].values[None, :],
                                                           spots["lng"].values[None, :]).min(axis=1)).round()
            table(c2, {"name": "Site", "address": "Address", "phone": "Phone",
                       "hotspot_min": "Walk to hot spot (min)"}, 380)
    with t2:
        about("healthcare", "hotspots", "transport")

elif tk == "transport":
    t1, t2 = st.tabs(["Access to help", "About the data"])
    with t1:
        if transit is None:
            st.info("Transit stops haven't been downloaded yet.")
        else:
            st.markdown(f"Share of each kind of place within a 5-minute walk (a quarter mile) of a bus or trolley stop. "
                        f"The living budget sets aside about **{money(budget.get('transp'))}/mo** for transportation here.")
            rows = [(lbl, R.within(df, transit, 0.25)) for lbl, df in
                    [("Meal sites", meals), ("Clinics", clinics), ("Childcare centers", cc), ("SNAP stores", snap),
                     ("Rentals", D["rentals"]), ("Need hot spots", spots)] if df is not None and len(df)]
            hbar([r[0] for r in rows], [r[1] for r in rows], R.LAYER["transit"].color,
                 "Within a 5-minute walk of a stop", fmt=pct)
    with t2:
        about("transport")

else:
    t1, t2 = st.tabs(["What's on the map", "About the data"])
    with t1:
        rows = [(R.LAYER[k].label, len(df)) for k, df in
                [("leftovers", posts), ("hotspots", spots), ("meals", meals), ("snap", snap), ("childcare", cc),
                 ("clinics", clinics), ("transit", transit), ("affordable", aff), ("rentals", rentals)]
                if df is not None and len(df)]
        hbar([r[0] for r in rows], [r[1] for r in rows], T.accent, "Places in the pilot area", fmt=lambda v: f"{v:,.0f}")
    with t2:
        about("food", "hotspots", "affordable", "housing", "childcare", "healthcare", "transport")
