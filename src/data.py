"""Load the processed tables and boundaries (plain pandas, no Streamlit)."""

import json
from dataclasses import dataclass, field

import pandas as pd

from .config import GEO_DIR, PROCESSED, puma_short_name, tract_label
from .geo import clean_geometry, feature_bbox, load_geojson


@dataclass
class AppData:
    county: pd.Series
    summary: dict
    puma: pd.DataFrame
    tract: pd.DataFrame
    tiers: pd.DataFrame
    hh_types: pd.DataFrame
    aid: pd.DataFrame
    puma_geo: dict
    tract_geo: dict
    geo_is_mock: bool
    has_hpi: bool = False
    tract_bbox: dict = field(default_factory=dict)
    puma_bbox: dict = field(default_factory=dict)

    def name(self, level, area_id):
        if level == "county":
            return "San Diego County"
        if level == "puma":
            return self.puma.at[area_id, "name"] if area_id in self.puma.index else f"PUMA {area_id}"
        return tract_label(area_id)

    def row(self, level, area_id):
        if level == "county":
            return self.county
        return (self.puma if level == "puma" else self.tract).loc[area_id]


def _read(name, **kw):
    return pd.read_csv(PROCESSED / name, dtype={"id": str, "puma": str}, **kw)


def missing_files():
    need = [PROCESSED / f for f in ["puma_metrics.csv", "tract_metrics.csv", "county_metrics.csv",
                                    "county_summary.json", "tiers.csv", "hh_types.csv", "aid_grid.csv"]]
    need += [GEO_DIR / "pumas.geojson", GEO_DIR / "tracts.geojson"]
    return [p for p in need if not p.exists()]


def load_all():
    puma = _read("puma_metrics.csv").set_index("id")
    tract = _read("tract_metrics.csv").set_index("id")
    county = _read("county_metrics.csv").set_index("id").iloc[0]
    summary = json.loads((PROCESSED / "county_summary.json").read_text())

    puma_geo = load_geojson(GEO_DIR / "pumas.geojson")
    for f in puma_geo["features"]:  # drop sliver holes left from merging tracts
        f["geometry"] = clean_geometry(f["geometry"])
    tract_geo = load_geojson(GEO_DIR / "tracts.geojson")
    meta_path = GEO_DIR / "meta.json"
    mock = json.loads(meta_path.read_text()).get("mock", True) if meta_path.exists() else True

    puma["name"] = [puma_short_name(i) for i in puma.index]  # official 2020 Census names
    tract["name"] = [tract_label(i) for i in tract.index]

    return AppData(
        county=county, summary=summary, puma=puma, tract=tract,
        tiers=_read("tiers.csv"), hh_types=_read("hh_types.csv"), aid=_read("aid_grid.csv"),
        puma_geo=puma_geo, tract_geo=tract_geo, geo_is_mock=mock,
        has_hpi="hpi_pctile" in tract.columns and tract["hpi_pctile"].notna().any(),
        tract_bbox={f["properties"]["id"]: feature_bbox(f) for f in tract_geo["features"]},
        puma_bbox={f["properties"]["id"]: feature_bbox(f) for f in puma_geo["features"]},
    )


def tiers_for(data, level, area_id):
    from .config import TIERS
    key = "06073" if level == "county" else area_id
    t = data.tiers[(data.tiers["level"] == level) & (data.tiers["id"] == key)]
    return t.set_index("tier")["households"].reindex(TIERS).fillna(0)
