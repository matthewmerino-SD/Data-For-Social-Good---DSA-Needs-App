"""
Download the Food & Resources Map layers for a pilot area.

  python scripts/fetch_resources.py                 (Downtown & East Village)
  python scripts/fetch_resources.py --area downtown --skip rentals

Needs internet. Each source is downloaded on its own, so one failure doesn't stop the rest.
Writes small clipped files to data/resources/<area>/. Rerun any time to refresh.

Sources (all public):
  restaurants, meal sites   OpenStreetMap via the Overpass API (ODbL, credit OpenStreetMap contributors)
  encampment reports        City of San Diego Get It Done 311 open data (data.sandiego.gov)
  SNAP stores               USDA FNS SNAP Retailer Locator
  childcare centers         SANDAG, from CA Community Care Licensing
  rent index by ZIP         Zillow Observed Rent Index (ZORI), Zillow Research
  ZIP outlines              US Census 2020 ZCTA cartographic boundaries (needs geopandas)
  affordable housing        HUD: tax-credit (LIHTC), public housing and HUD-assisted multifamily properties
  health clinics            HRSA Health Center Service Delivery Sites (federally funded, sliding-scale fees)
  transit stops             SANDAG regional GTFS transit stops (MTS and NCTD)
  rental listings           RentCast API, only if RENTCAST_API_KEY is in .streamlit/secrets.toml
"""

import argparse
import io
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.resources import AREAS, DEFAULT_AREA, FILES, area_dir  # noqa: E402

UA = {"User-Agent": "USD-MSBA-needs-assessment/1.0 (student project; contact via GitHub)"}
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
GID_BASE = "https://seshat.datasd.org/get_it_done_reports/get_it_done_requests_{}_datasd.csv"
SNAP_URL = ("https://services1.arcgis.com/RLQu0rK7h4kbsBq5/arcgis/rest/services/"
            "snap_retailer_location_data/FeatureServer/0/query")
CHILDCARE_URL = "https://geo.sandag.org/server/rest/services/Hosted/Child_Care_Centers/FeatureServer/0/query"
ZORI_URLS = [
    "https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_month.csv",
    "https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_sa_month.csv",
]
ZCTA_URLS = [
    "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip",
]
HUD_LAYERS = [
    ("Tax-credit (LIHTC)", "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/LIHTC/FeatureServer/0/query"),
    ("Public housing", "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
                       "Public_Housing_Developments/FeatureServer/0/query"),
    ("HUD-assisted", "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
                     "MULTIFAMILY_PROPERTIES_ASSISTED/FeatureServer/0/query"),
]
HRSA_URL = "https://data.hrsa.gov/DataDownload/DD_Files/Health_Center_Service_Delivery_and_LookAlike_Sites.csv"
TRANSIT_URL = "https://geo.sandag.org/server/rest/services/Hosted/Transit_Stops_GTFS/FeatureServer/0/query"
RENTCAST_URL = "https://api.rentcast.io/v1/listings/rental/long-term"
KEEP_DAYS = 730  # two years of encampment reports


def save(df, area, key):
    p = area_dir(area.key) / FILES[key]
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


def step(name):
    print(f"\n== {name}")
    return time.time()


# ------------------------------------------------------------------ OpenStreetMap
def overpass(query):
    for url in OVERPASS:
        try:
            r = requests.post(url, data={"data": query}, headers=UA, timeout=180)
            r.raise_for_status()
            return r.json()["elements"]
        except Exception as e:  # noqa: BLE001
            print(f"  {url} failed ({type(e).__name__}: {e})")
    raise RuntimeError("all Overpass servers failed")


def _address(t):
    num, street = t.get("addr:housenumber", ""), t.get("addr:street", "")
    return f"{num} {street}".strip()


def osm_rows(elements):
    rows = []
    for e in elements:
        t = e.get("tags", {})
        lat = e.get("lat") or (e.get("center") or {}).get("lat")
        lng = e.get("lon") or (e.get("center") or {}).get("lon")
        if lat is None or not t.get("name"):
            continue
        kind = t.get("amenity") or t.get("shop") or ""
        if kind == "social_facility":
            kind = t.get("social_facility", "social_facility")
        rows.append({"id": f"{e['type'][0]}{e['id']}", "name": t["name"], "kind": kind,
                     "cuisine": t.get("cuisine", ""), "address": _address(t), "zip": t.get("addr:postcode", ""),
                     "lat": lat, "lng": lng, "hours": t.get("opening_hours", ""),
                     "phone": t.get("phone", t.get("contact:phone", "")),
                     "website": t.get("website", t.get("contact:website", "")),
                     "operator": t.get("operator", ""), "for": t.get("social_facility:for", "")})
    return pd.DataFrame(rows).drop_duplicates("id")


def fetch_osm(area):
    t0 = step("OpenStreetMap: restaurants and meal sites")
    bb = f"{area.south},{area.west},{area.north},{area.east}"
    food = overpass(f"""[out:json][timeout:120];
(nwr["amenity"~"^(restaurant|fast_food|cafe|food_court|ice_cream|pub|bar)$"]({bb});
 nwr["shop"~"^(bakery|deli|pastry)$"]({bb}););
out center tags;""")
    rest = osm_rows(food)
    rest = rest[~rest["kind"].isin(["bar", "pub"]) | rest["cuisine"].ne("")]  # bars only if they serve food
    print(f"  {len(rest)} restaurants, cafes and bakeries ({time.time() - t0:.0f}s)")
    save(rest, area, "restaurants")

    help_ = overpass(f"""[out:json][timeout:120];
(nwr["amenity"="social_facility"]({bb});
 nwr["social_facility"]({bb});
 nwr["social_facility:for"~"homeless"]({bb});
 nwr["amenity"="food_bank"]({bb});
 nwr["amenity"="food_sharing"]({bb});
 nwr["social_facility"="food_bank"]({bb}););
out center tags;""")
    meals = osm_rows(help_)
    if len(meals):  # keep food and homeless services, not nursing homes or group homes
        keep = meals["kind"].isin(["food_bank", "soup_kitchen", "shelter", "outreach", "food_sharing"]) | \
            meals["for"].str.contains("homeless", case=False, na=False)
        meals = meals[keep]
    extra = area_dir(area.key) / "meal_sites_extra.csv"
    if not extra.exists():
        pd.DataFrame(columns=["id", "name", "kind", "address", "lat", "lng", "hours", "phone", "website"]).to_csv(
            extra, index=False)
        print(f"  created {extra.name}: add meal providers OpenStreetMap is missing (one row each, with lat/lng)")
    print(f"  {len(meals)} pantries, meal sites and shelters:", dict(meals["kind"].value_counts()) if len(meals) else "")
    save(meals, area, "meals")
    return {"restaurants": len(rest), "meals": len(meals)}


# ------------------------------------------------------------------ Get It Done
def fetch_encampments(area):
    t0 = step("City of San Diego Get It Done: encampment reports")
    year = datetime.now().year
    files = ["open", f"closed_{year}", f"closed_{year - 1}", f"closed_{year - 2}"]
    cutoff = pd.Timestamp.now() - timedelta(days=KEEP_DAYS)
    cols = ["service_request_id", "date_requested", "service_name", "service_name_detail", "status",
            "lat", "lng", "zipcode", "comm_plan_name"]
    parts, names = [], pd.Series(dtype=int)
    for f in files:
        url = GID_BASE.format(f)
        try:
            print(f"  reading {url}")
            for chunk in pd.read_csv(url, usecols=lambda c: c in cols, chunksize=200_000,
                                     dtype=str, storage_options=UA):
                text = chunk["service_name"].fillna("")
                if "service_name_detail" in chunk:
                    text = text + " " + chunk["service_name_detail"].fillna("")
                hit = chunk[text.str.contains("encamp|homeless", case=False)]
                names = names.add(hit["service_name"].value_counts(), fill_value=0)
                hit = hit.assign(lat=pd.to_numeric(hit["lat"], errors="coerce"),
                                 lng=pd.to_numeric(hit["lng"], errors="coerce"),
                                 date=pd.to_datetime(hit["date_requested"], errors="coerce", format="mixed"))
                hit = hit[area.contains(hit["lat"], hit["lng"]) & (hit["date"] >= cutoff)]
                parts.append(hit)
        except Exception as e:  # noqa: BLE001
            print(f"  skipped ({type(e).__name__}: {e})")
    if not parts:
        raise RuntimeError("no Get It Done files could be read")
    enc = pd.concat(parts).drop_duplicates("service_request_id")
    enc = enc.rename(columns={"zipcode": "zip", "comm_plan_name": "community"})
    enc = enc[["date", "lat", "lng", "status", "service_name", "zip", "community"]].sort_values("date")
    print("  report types matched (citywide):", {k: int(v) for k, v in names.sort_values(ascending=False).items()})
    print(f"  {len(enc)} reports in the area since {cutoff:%Y-%m-%d} ({time.time() - t0:.0f}s)")
    save(enc, area, "encampments")
    return {"encampments": len(enc), "encampments_from": f"{enc['date'].min():%Y-%m-%d}",
            "encampments_to": f"{enc['date'].max():%Y-%m-%d}"}


# ------------------------------------------------------------------ ArcGIS layers
def arcgis(url, area, where="1=1"):
    rows, offset = [], 0
    while True:
        r = requests.get(url, params={
            "where": where, "geometry": f"{area.west},{area.south},{area.east},{area.north}",
            "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*", "outSR": 4326, "returnGeometry": "true", "f": "json",
            "resultOffset": offset, "resultRecordCount": 1000}, headers=UA, timeout=90)
        r.raise_for_status()
        js = r.json()
        if "error" in js:
            raise RuntimeError(js["error"])
        feats = js.get("features", [])
        for f in feats:
            g = f.get("geometry") or {}
            rows.append({**f["attributes"], "_x": g.get("x"), "_y": g.get("y")})
        if not js.get("exceededTransferLimit") or not feats:
            break
        offset += len(feats)
    return pd.DataFrame(rows)


def fetch_snap(area):
    t0 = step("USDA SNAP retailers")
    df = arcgis(SNAP_URL, area, "State='CA'")
    out = pd.DataFrame({
        "id": df.get("Record_ID", df.index).astype(str), "name": df["Store_Name"].str.title(),
        "kind": df.get("Store_Type", ""), "address": df["Store_Street_Address"].str.title(),
        "zip": df["Zip_Code"].astype(str).str[:5],
        "lat": df["Latitude"].fillna(df["_y"]), "lng": df["Longitude"].fillna(df["_x"])})
    out = out[area.contains(out["lat"], out["lng"])]
    print(f"  {len(out)} stores:", dict(out["kind"].value_counts()), f"({time.time() - t0:.0f}s)")
    save(out, area, "snap")
    return {"snap": len(out)}


def fetch_childcare(area):
    t0 = step("SANDAG childcare centers")
    df = arcgis(CHILDCARE_URL, area)
    df = df[df["facilitytype"].str.contains("CENTER", case=False, na=False)]  # centers only, not homes
    df = df[df["facilitystatus"].str.contains("LICENSED", case=False, na=False)]
    out = pd.DataFrame({
        "id": df["facilitynumber"].astype("Int64").astype(str), "name": df["facilityname"].str.title(),
        "kind": df["facilitytype"].str.title(), "address": df["facilityaddress"].str.title(),
        "zip": df["facilityzip"].astype(str).str[:5], "capacity": df["facilitycapacity"],
        "phone": df["facilitytelephonenumber"], "lat": df["_y"], "lng": df["_x"]})
    out = out[area.contains(out["lat"], out["lng"])]
    print(f"  {len(out)} licensed centers, {out['capacity'].sum():,.0f} spots ({time.time() - t0:.0f}s)")
    save(out, area, "childcare")
    return {"childcare": len(out)}


def _col(df, *words):
    """First column whose name contains all the words (case-insensitive)."""
    for c in df.columns:
        if all(w in c.lower() for w in words):
            return c
    raise KeyError(f"no column with {words}")


def fetch_clinics(area):
    t0 = step("HRSA community health center sites")
    try:
        df = pd.read_csv(HRSA_URL, dtype=str, storage_options=UA, encoding_errors="replace")
        lng = pd.to_numeric(df[_col(df, "x coordinate")], errors="coerce")
        lat = pd.to_numeric(df[_col(df, "y coordinate")], errors="coerce")
        status = df[_col(df, "site status")] if any("site status" in c.lower() for c in df.columns) else "Active"
        out = pd.DataFrame({
            "id": df[_col(df, "bhcmis")] if any("bhcmis" in c.lower() for c in df.columns) else df.index.astype(str),
            "name": df[_col(df, "site name")], "kind": df[_col(df, "setting")] if any(
                "setting" in c.lower() for c in df.columns) else "Health center",
            "address": df[_col(df, "site address")], "zip": df[_col(df, "site postal")].str[:5],
            "phone": df[_col(df, "telephone")], "website": df[_col(df, "web")],
            "operator": df[_col(df, "health center name")] if any(
                "health center name" in c.lower() for c in df.columns) else "",
            "lat": lat, "lng": lng, "status": status})
        out = out[area.contains(out["lat"], out["lng"]) & out["status"].astype(str).str.contains("Active", case=False)]
        out = out.drop(columns="status").drop_duplicates(["name", "address"])
        out["source"] = "HRSA"
    except Exception as e:  # noqa: BLE001
        print(f"  HRSA download failed ({type(e).__name__}: {e}); using OpenStreetMap clinics instead")
        bb = f"{area.south},{area.west},{area.north},{area.east}"
        out = osm_rows(overpass(f"""[out:json][timeout:120];
(nwr["amenity"="clinic"]({bb}); nwr["healthcare"~"^(clinic|centre)$"]({bb}););
out center tags;"""))
        out["source"] = "OpenStreetMap"
    print(f"  {len(out)} clinic sites ({time.time() - t0:.0f}s)")
    save(out, area, "clinics")
    return {"clinics": len(out)}


def _first(df, names, default=""):
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series(default, index=df.index)


def fetch_affordable(area):
    t0 = step("HUD affordable housing (tax-credit, public housing, HUD-assisted)")
    parts = []
    for kind, url in HUD_LAYERS:
        try:
            df = arcgis(url, area)
        except Exception as e:  # noqa: BLE001
            print(f"  {kind}: failed ({type(e).__name__}: {e})")
            continue
        if df.empty:
            print(f"  {kind}: 0 properties")
            continue
        target = pd.Series("", index=df.index)
        for col, label in [("TRGT_ELD", "Seniors"), ("TRGT_FAM", "Families"), ("TRGT_DIS", "People with disabilities"),
                           ("TRGT_HML", "People experiencing homelessness")]:
            if col in df.columns:
                hit = df[col].astype(str).isin(["1", "1.0", "Y"])
                target = target.where(~hit, (target + ", " + label).str.lstrip(", "))
        out = pd.DataFrame({
            "name": _first(df, ["PROJECT", "PROJECT_NAME", "PROPERTY_NAME_TEXT"]).astype(str).str.title(),
            "kind": kind,
            "address": _first(df, ["STD_ADDR", "PROJ_ADD", "ADDRESS_LINE1_TEXT"]).astype(str).str.title(),
            "zip": _first(df, ["STD_ZIP5", "PROJ_ZIP", "ZIP_CODE"]).astype(str).str[:5],
            "units": pd.to_numeric(_first(df, ["N_UNITS", "TOTAL_UNITS", "TOTAL_DWELLING_UNITS", "TOTAL_UNIT_COUNT"],
                                          None), errors="coerce"),
            "low_income_units": pd.to_numeric(_first(df, ["LI_UNITS", "TOTAL_ASSISTED_UNIT_COUNT", "ACC_UNITS",
                                                         "TOTAL_UNITS"], None), errors="coerce"),
            "year": pd.to_numeric(_first(df, ["YR_PIS"], None), errors="coerce"),
            "serves": target,
            "operator": _first(df, ["FORMAL_PARTICIPANT_NAME", "MGMT_AGENT_ORG_NAME", "COMPANY"]).astype(str),
            "lat": pd.to_numeric(_first(df, ["LAT"], None), errors="coerce").fillna(df["_y"]),
            "lng": pd.to_numeric(_first(df, ["LON"], None), errors="coerce").fillna(df["_x"]),
        })
        out = out[area.contains(out["lat"], out["lng"])]
        print(f"  {kind}: {len(out)} properties, {out['low_income_units'].sum():,.0f} income-restricted units")
        parts.append(out)
    if not parts:
        raise RuntimeError("no HUD layer could be read")
    a = pd.concat(parts, ignore_index=True)
    a["year"] = a["year"].where(a["year"].between(1950, 2100))
    # the same building often appears as both tax-credit and HUD-assisted: keep one row, list both programs
    a["k"] = a["lat"].round(4).astype(str) + a["lng"].round(4).astype(str)
    a = a.sort_values("low_income_units", ascending=False).groupby("k", as_index=False).agg(
        name=("name", "first"), kind=("kind", lambda s: " + ".join(sorted(set(s)))), address=("address", "first"),
        zip=("zip", "first"), units=("units", "max"), low_income_units=("low_income_units", "max"),
        year=("year", "max"), serves=("serves", lambda s: ", ".join(sorted({x for v in s for x in str(v).split(", ")
                                                                         if x and x != "nan"}))),
        operator=("operator", "first"), lat=("lat", "first"), lng=("lng", "first"))
    a.insert(0, "id", "h" + a.index.astype(str))
    a = a.drop(columns="k")
    print(f"  {len(a)} properties after merging duplicates, {a['low_income_units'].sum():,.0f} income-restricted "
          f"units ({time.time() - t0:.0f}s)")
    save(a, area, "affordable")
    return {"affordable": len(a)}


def fetch_transit(area):
    t0 = step("SANDAG transit stops")
    df = arcgis(TRANSIT_URL, area)
    out = pd.DataFrame({
        "id": df["stop_uid"].astype(str), "name": df["stop_name"], "kind": df["stop_agency"].fillna(""),
        "station": df["location_type"].astype(str).isin(["1", "1.0"]) | df["stop_name"].str.contains(
            "Station|Transit Center", case=False, na=False),
        "wheelchair": df["wheelchair_boarding"].astype(str).isin(["1", "1.0"]),
        "lat": pd.to_numeric(df["stop_lat"], errors="coerce").fillna(df["_y"]),
        "lng": pd.to_numeric(df["stop_lon"], errors="coerce").fillna(df["_x"])})
    out = out[area.contains(out["lat"], out["lng"])].drop_duplicates("id")
    print(f"  {len(out)} stops, {int(out['station'].sum())} stations ({time.time() - t0:.0f}s)")
    save(out, area, "transit")
    return {"transit": len(out)}


# ------------------------------------------------------------------ rent
def fetch_zori(area):
    t0 = step("Zillow Observed Rent Index by ZIP")
    for url in ZORI_URLS:
        try:
            df = pd.read_csv(url, dtype={"RegionName": str}, storage_options=UA)
            break
        except Exception as e:  # noqa: BLE001
            print(f"  {url} failed ({type(e).__name__}: {e})")
    else:
        raise RuntimeError("ZORI download failed")
    df = df[(df["State"] == "CA") & (df["CountyName"] == "San Diego County")]
    dates = [c for c in df.columns if c[:2] in ("19", "20")][-37:]  # last 3 years
    out = df[["RegionName", "City"] + dates].rename(columns={"RegionName": "zip", "City": "city"})
    out["zip"] = out["zip"].str.zfill(5)
    print(f"  {len(out)} San Diego County ZIPs, latest month {dates[-1]} ({time.time() - t0:.0f}s)")
    save(out, area, "zori")
    return {"zori_zips": len(out), "zori_month": dates[-1]}


def fetch_zcta(area, zips):
    t0 = step("Census ZIP (ZCTA) outlines")
    import geopandas as gpd
    pad = 0.03
    bbox = (area.west - pad, area.south - pad, area.east + pad, area.north + pad)
    for url in ZCTA_URLS:
        try:
            g = gpd.read_file(url, bbox=bbox)
            break
        except Exception as e:  # noqa: BLE001
            print(f"  {url} failed ({type(e).__name__}: {e})")
    else:
        raise RuntimeError("ZCTA download failed")
    col = next(c for c in g.columns if c.upper().startswith("ZCTA5"))
    g = g.to_crs(4326)
    g = g[g[col].isin(zips)] if zips else g
    g = g[[col, "geometry"]].rename(columns={col: "zip"})
    g["geometry"] = g.geometry.simplify(0.0002)
    p = area_dir(area.key) / FILES["zcta"]
    p.write_text(g.to_json())
    print(f"  {len(g)} ZIP outlines ({time.time() - t0:.0f}s)")
    return {"zcta": len(g)}


def secret(name):
    p = ROOT / ".streamlit" / "secrets.toml"
    if not p.exists():
        return None
    import tomllib
    return tomllib.loads(p.read_text(encoding="utf-8")).get(name)


def fetch_rentals(area):
    t0 = step("RentCast rental listings")
    key = secret("RENTCAST_API_KEY")
    if not key:
        print("  skipped: add RENTCAST_API_KEY to .streamlit/secrets.toml to include live listings")
        return {}
    lat, lng = area.center
    r = requests.get(RENTCAST_URL, headers={"X-Api-Key": key, "Accept": "application/json"}, timeout=60,
                     params={"latitude": lat, "longitude": lng, "radius": 2, "status": "Active", "limit": 500})
    r.raise_for_status()
    js = r.json()
    rows = js if isinstance(js, list) else js.get("data", [])
    out = pd.DataFrame([{
        "id": x.get("id"), "address": x.get("formattedAddress"), "zip": x.get("zipCode"),
        "lat": x.get("latitude"), "lng": x.get("longitude"), "price": x.get("price"),
        "beds": x.get("bedrooms"), "baths": x.get("bathrooms"), "sqft": x.get("squareFootage"),
        "type": x.get("propertyType"), "listed": x.get("listedDate"), "days_on_market": x.get("daysOnMarket"),
    } for x in rows])
    if out.empty:
        print("  no listings returned")
        return {"rentals": 0}
    out = out[area.contains(out["lat"], out["lng"]) & out["price"].notna()]
    print(f"  {len(out)} active listings, median ${out['price'].median():,.0f}/mo ({time.time() - t0:.0f}s)")
    save(out, area, "rentals")
    return {"rentals": len(out)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default=DEFAULT_AREA, choices=sorted(AREAS))
    ap.add_argument("--skip", nargs="*", default=[],
                    help="any of: osm encampments snap childcare clinics transit affordable zori zcta rentals")
    a = ap.parse_args()
    area = AREAS[a.area]
    print(f"Fetching layers for {area.name}")
    meta_p = area_dir(area.key) / FILES["meta"]
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta.update({"area": area.key, "area_name": area.name})
    jobs = [("osm", fetch_osm), ("encampments", fetch_encampments), ("snap", fetch_snap),
            ("childcare", fetch_childcare), ("clinics", fetch_clinics), ("transit", fetch_transit),
            ("affordable", fetch_affordable),
            ("zori", fetch_zori),
            ("zcta", lambda ar: fetch_zcta(ar, list(ar.zips))), ("rentals", fetch_rentals)]
    failed = []
    for name, fn in jobs:
        if name in a.skip:
            continue
        try:
            got = fn(area)
            meta.setdefault("fetched", {})[name] = datetime.now().isoformat(timespec="minutes")
            meta.setdefault("counts", {}).update(got or {})
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAILED: {type(e).__name__}: {e}")
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=1))
    print("\nDone." + (f" These failed and can be retried: {', '.join(failed)}" if failed else " All sources saved."))
    print(f"Files are in {area_dir(area.key)}")


if __name__ == "__main__":
    main()
