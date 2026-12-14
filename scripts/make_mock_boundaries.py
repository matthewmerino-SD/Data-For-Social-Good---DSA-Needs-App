"""
Create placeholder boundaries so the app runs before real shapes are downloaded.

  python scripts/make_mock_boundaries.py

PUMAs become blocks in a grid over San Diego County and each tract a small square
inside its PUMA. Shapes are fake; the data attached to them is real.
Replace with real shapes using scripts/fetch_boundaries.py.
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import GEO_DIR, PROCESSED  # noqa: E402

WEST, SOUTH, EAST, NORTH = -117.45, 32.55, -116.15, 33.45


def square(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def main():
    t = pd.read_csv(PROCESSED / "tract_metrics.csv", dtype={"id": str, "puma": str})
    pumas = sorted(t["puma"].unique())
    cols = math.ceil(math.sqrt(len(pumas) * 1.4))
    rows = math.ceil(len(pumas) / cols)
    pw, ph = (EAST - WEST) / cols, (NORTH - SOUTH) / rows
    puma_feats, tract_feats = [], []
    for i, p in enumerate(pumas):
        c, r = i % cols, i // cols
        x0, y1 = WEST + c * pw, NORTH - r * ph
        x1, y0 = x0 + pw, y1 - ph
        puma_feats.append({"type": "Feature", "geometry": square(x0, y0, x1, y1),
                           "properties": {"id": p, "name": f"PUMA {p} (mock shape)"}})
        ids = sorted(t.loc[t["puma"] == p, "id"])
        k = math.ceil(math.sqrt(len(ids)))
        tw, th = pw / k, ph / k
        for j, g in enumerate(ids):
            cc, rr = j % k, j // k
            a0, b1 = x0 + cc * tw, y1 - rr * th
            tract_feats.append({"type": "Feature", "geometry": square(a0, b1 - th, a0 + tw, b1),
                                "properties": {"id": g, "puma": p}})
    GEO_DIR.mkdir(parents=True, exist_ok=True)
    (GEO_DIR / "pumas.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": puma_feats}))
    (GEO_DIR / "tracts.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": tract_feats}))
    (GEO_DIR / "meta.json").write_text(json.dumps({"source": "mock grid", "mock": True}))
    print(f"Wrote mock shapes: {len(puma_feats)} PUMAs, {len(tract_feats)} tracts")


if __name__ == "__main__":
    main()
