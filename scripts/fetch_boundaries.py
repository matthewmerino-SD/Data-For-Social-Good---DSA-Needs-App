"""
Download real 2020 census tract boundaries for San Diego County and build PUMA outlines.

  python scripts/fetch_boundaries.py

Run AFTER scripts/build_data.py (it needs data/processed/tract_metrics.csv).
Needs internet and geopandas (pip install geopandas).

How PUMAs and tracts line up:
  2020 tracts nest exactly inside 2020 PUMAs (PUMAs are built from whole tracts).
  So instead of downloading a separate PUMA map that may not match the simplified
  tract shapes, we DISSOLVE the tracts by the PUMA code in our data. The outlines then
  line up perfectly with the tracts by construction. PUMA names come from the Census
  PUMA file when it downloads; otherwise "PUMA 07314" style labels are used.

Writes data/geo/tracts.geojson and data/geo/pumas.geojson (replacing the mock files).
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import GEO_DIR, PROCESSED  # noqa: E402
from src.geo import clean_geometry  # noqa: E402

TRACT_URLS = [
    "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_06_tract_500k.zip",
    "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_06_tract_500k.zip",
    "https://www2.census.gov/geo/tiger/TIGER2023/TRACT/tl_2023_06_tract.zip",
]
PUMA_URLS = [
    "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_06_puma20_500k.zip",
    "https://www2.census.gov/geo/tiger/TIGER2023/PUMA20/tl_2023_06_puma20.zip",
    "https://www2.census.gov/geo/tiger/TIGER2022/PUMA20/tl_2022_06_puma20.zip",
]
COUNTY_PUMA_NAMES = ("https://gis-public.sandiegocounty.gov/arcgis/rest/services/sdep_warehouse/"
                     "CENSUS_PUMA_TIGER2020/MapServer/0/query")
SIMPLIFY_DEG = 0.0002  # about 20 m; keeps files small while shapes stay accurate


def short_name(full):
    """'San Diego County (South)--San Diego City (Southeast/Encanto & Skyline) PUMA'
    -> 'San Diego City (Southeast/Encanto & Skyline)'"""
    s = str(full).replace(" PUMA", "").strip()
    return s.split("--", 1)[1] if "--" in s else s


def names_from_county():
    """PUMA names from the County of San Diego GIS service (no geopandas needed)."""
    import requests
    r = requests.get(COUNTY_PUMA_NAMES, params={"where": "1=1", "outFields": "*",
                                                "returnGeometry": "false", "f": "json"}, timeout=60)
    r.raise_for_status()
    rows = [f["attributes"] for f in r.json().get("features", [])]
    out = {}
    for a in rows:
        code = next((str(v).zfill(5)[-5:] for k, v in a.items() if k.upper().startswith("PUMACE")), None)
        name = next((v for k, v in a.items() if k.upper().startswith("NAMELSAD")), None)
        if code and name:
            out[code] = name
    return out


def read_first(urls, what):
    import geopandas as gpd
    for u in urls:
        try:
            print(f"Downloading {what}: {u}")
            return gpd.read_file(u)
        except Exception as e:  # noqa: BLE001
            print(f"  failed ({type(e).__name__}: {e})")
    return None


def col_like(gdf, *names):
    for n in names:
        for c in gdf.columns:
            if c.upper() == n:
                return c
    return None


def write_geojson(gdf, path, clean=False):
    import shapely
    gdf = gdf.copy()
    gdf["geometry"] = shapely.set_precision(gdf.geometry.values, 1e-5)
    gj = json.loads(gdf.to_crs(4326).to_json(drop_id=True))
    if clean:
        for f in gj["features"]:
            f["geometry"] = clean_geometry(f["geometry"])
    path.write_text(json.dumps(gj))
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(gdf)} shapes)")


def main():
    try:
        import geopandas  # noqa: F401
    except ImportError:
        sys.exit("Needs geopandas: pip install geopandas")
    tm = PROCESSED / "tract_metrics.csv"
    if not tm.exists():
        sys.exit("Run scripts/build_data.py first")
    tracts_data = pd.read_csv(tm, dtype={"id": str, "puma": str}).set_index("id")

    tr = read_first(TRACT_URLS, "tracts")
    if tr is None:
        sys.exit("Could not download tract boundaries. Download one of TRACT_URLS manually "
                 "and change TRACT_URLS to the local zip path.")
    gid = col_like(tr, "GEOID", "GEOID20")
    tr = tr[tr[gid].astype(str).str.startswith("06073")].to_crs(4326)
    tr = tr[[gid, "geometry"]].rename(columns={gid: "id"})
    tr["id"] = tr["id"].astype(str)
    tr["puma"] = tr["id"].map(tracts_data["puma"])

    missing_geo = sorted(set(tracts_data.index) - set(tr["id"]))
    no_data = tr["puma"].isna().sum()
    print(f"Tracts with data but no shape: {len(missing_geo)} {missing_geo[:5]}")
    print(f"Shapes with no data (water, military, uninhabited): {no_data}")
    tr = tr[tr["puma"].notna()]

    # Dissolve full-detail tracts first, then simplify both layers (avoids sliver gaps)
    pumas = tr.dissolve(by="puma", as_index=False)[["puma", "geometry"]].rename(columns={"puma": "id"})
    pumas["geometry"] = pumas.geometry.simplify(SIMPLIFY_DEG, preserve_topology=True)
    tr["geometry"] = tr.geometry.simplify(SIMPLIFY_DEG, preserve_topology=True)
    names = {}
    pf = read_first(PUMA_URLS, "PUMA names")
    if pf is not None:
        code = col_like(pf, "PUMACE20", "PUMACE")
        name = col_like(pf, "NAMELSAD20", "NAMELSAD")
        if code and name:
            names = dict(zip(pf[code].astype(str).str.zfill(5), pf[name]))
    if not names:
        try:
            print("Getting PUMA names from the County of San Diego GIS service...")
            names = names_from_county()
        except Exception as e:  # noqa: BLE001
            print(f"  failed ({e}); using 'PUMA 07xxx' labels")
    pumas["name"] = pumas["id"].map(lambda i: short_name(names[i]) if i in names else f"PUMA {i}")
    pumas["full_name"] = pumas["id"].map(names).fillna("")

    GEO_DIR.mkdir(parents=True, exist_ok=True)
    write_geojson(tr, GEO_DIR / "tracts.geojson")
    write_geojson(pumas, GEO_DIR / "pumas.geojson", clean=True)
    meta = {"source": "US Census Bureau cartographic boundaries", "mock": False}
    (GEO_DIR / "meta.json").write_text(json.dumps(meta))
    print("Done. Restart the app to see real boundaries.")


if __name__ == "__main__":
    main()
