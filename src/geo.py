"""GeoJSON helpers in plain Python (no geopandas needed to run the app)."""

import json


def load_geojson(path):
    with open(path) as f:
        gj = json.load(f)
    for feat in gj["features"]:
        props = feat.setdefault("properties", {})
        props["id"] = str(props.get("id"))
        if "puma" in props and props["puma"] is not None:
            props["puma"] = str(props["puma"]).zfill(5)
    return gj


def _coords(geom):
    t = geom["type"]
    c = geom["coordinates"]
    if t == "Polygon":
        rings = c
    elif t == "MultiPolygon":
        rings = [r for poly in c for r in poly]
    else:
        raise ValueError(f"Unsupported geometry {t}")
    for ring in rings:
        for x, y in ring:
            yield x, y


def feature_bbox(feature):
    """(min_lon, min_lat, max_lon, max_lat)"""
    xs, ys = zip(*_coords(feature["geometry"]))
    return min(xs), min(ys), max(xs), max(ys)


def union_bbox(boxes):
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def expand(b, frac=0.15):
    dx, dy = (b[2] - b[0]) * frac, (b[3] - b[1]) * frac
    return b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy


def intersects(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def to_folium_bounds(b):
    """bbox -> [[south, west], [north, east]] for folium fit_bounds"""
    return [[b[1], b[0]], [b[3], b[2]]]


def make_feature(feature, **props):
    return {"type": "Feature", "geometry": feature["geometry"], "properties": props}


# ------------------------------------------------------------------ cleaning dissolved shapes
def ring_area(ring):
    """Planar area of a ring in square degrees (shoelace)."""
    s = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def clean_geometry(geom, min_hole=1e-5, min_part=1e-6):
    """Remove sliver holes and tiny fragments left when tracts are merged into PUMAs.
    1e-5 square degrees is about 0.1 km2: real holes (an enclave PUMA) are far larger."""
    def clean_poly(rings):
        return [rings[0]] + [r for r in rings[1:] if ring_area(r) >= min_hole]
    if geom["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": clean_poly(geom["coordinates"])}
    if geom["type"] == "MultiPolygon":
        parts = [clean_poly(p) for p in geom["coordinates"] if ring_area(p[0]) >= min_part]
        if len(parts) == 1:
            return {"type": "Polygon", "coordinates": parts[0]}
        return {"type": "MultiPolygon", "coordinates": parts}
    return geom
