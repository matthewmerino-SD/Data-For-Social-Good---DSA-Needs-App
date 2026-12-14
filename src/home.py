"""HTML building blocks for the Home page (pure Python, so they can be previewed outside Streamlit)."""

import base64
import math

from .colors import PALETTE, classify

CSS = """
<style>
.hp-hero {display:grid; grid-template-columns:minmax(0,1.35fr) minmax(0,1fr); gap:24px 32px; align-items:center;
  background:linear-gradient(135deg,#0d2440 0%,#143a63 60%,#1b4f86 100%); color:#fff; border-radius:20px;
  padding:34px 36px 30px; box-shadow:0 10px 30px rgba(13,36,64,.25);}
.hp-eyebrow {font-size:.8rem; letter-spacing:.14em; text-transform:uppercase; color:#9fc8f0; font-weight:700;}
.hp-hero h1 {font-size:clamp(1.9rem,3.1vw,2.9rem); line-height:1.08; margin:.35rem 0 .7rem; color:#fff; font-weight:800;}
.hp-hero p.lead {font-size:1.05rem; line-height:1.5; color:#d6e4f2; margin:0; max-width:46rem;}
.hp-stats {grid-column:1 / -1; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px;}
.hp-stat {background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.14); border-radius:14px; padding:14px 14px 12px;}
.hp-stat .n {font-size:clamp(2rem,3.2vw,3.1rem); font-weight:800; line-height:1; letter-spacing:-.02em; white-space:nowrap;}
.hp-stat .l {font-size:.92rem; line-height:1.3; color:#d6e4f2; margin-top:8px;}
.hp-hot {color:#ff9b85;} .hp-cool {color:#8fd0ff;} .hp-white {color:#fff;} .hp-gold {color:#ffd27a;}
.hp-map {text-align:center;}
.hp-map img {width:100%; height:auto; max-height:340px; object-fit:contain; filter:drop-shadow(0 6px 14px rgba(0,0,0,.35));}
.hp-legend {display:flex; align-items:center; justify-content:center; gap:6px; font-size:.78rem; color:#cfe0f1; margin-top:6px;}
.hp-legend span.sw {display:inline-block; width:22px; height:10px; border-radius:3px;}
.hp-compare {margin:22px 0 6px; padding:22px 26px; border-radius:16px; background:#f6f8fb; border:1px solid #e3e8ef;}
.hp-compare h3 {margin:0 0 14px; font-size:1.25rem; color:#1f2328;}
.hp-row {display:grid; grid-template-columns:200px minmax(0,1fr); align-items:center; gap:14px; margin:10px 0;}
.hp-row .k {font-size:.95rem; color:#3d4651; font-weight:600;}
.hp-bar {box-sizing:border-box; height:34px; border-radius:9px; display:flex; align-items:center; padding:0 12px; color:#fff;
  font-weight:800; font-size:1.05rem; white-space:nowrap;}
.hp-note {font-size:.92rem; color:#5b6470; margin-top:10px;}
.hp-sec {font-size:1.6rem; font-weight:800; color:#1f2328; margin:30px 0 4px;}
.hp-secsub {color:#5b6470; margin-bottom:8px;}
.hp-q {display:flex; align-items:center; gap:10px; margin-bottom:6px;}
.hp-badge {background:#1f6fb2; color:#fff; font-weight:800; border-radius:999px; width:30px; height:30px;
  display:inline-flex; align-items:center; justify-content:center; font-size:.95rem; flex:0 0 30px;}
.hp-ask {font-size:.82rem; letter-spacing:.1em; text-transform:uppercase; color:#1f6fb2; font-weight:800;}
.hp-big {font-size:clamp(2.2rem,3.6vw,3.2rem); font-weight:800; color:#b30000; line-height:1.1; margin:6px 0 10px; letter-spacing:-.02em;}
.hp-ans {font-size:1.2rem; font-weight:700; color:#1f2328; line-height:1.3; margin-bottom:8px;}
.hp-why {font-size:.97rem; line-height:1.55; color:#4a535e;}
.hp-mini {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; margin-top:12px;}
.hp-mini div {background:#f6f8fb; border:1px solid #e3e8ef; border-radius:10px; padding:8px 10px;}
.hp-mini b {display:block; font-size:1.35rem; color:#1f2328; white-space:nowrap;}
.hp-mini span {font-size:.85rem; color:#5b6470; white-space:nowrap;}
@media (max-width: 900px) { .hp-hero {grid-template-columns:1fr;} .hp-stats {grid-template-columns:repeat(2,1fr);} }
</style>
"""


def _project(lon, lat, lat0):
    return lon * math.cos(math.radians(lat0)), -lat


def county_svg(tract_geo, values, worse="high", width=520, highlight=None, highlight_color="#1f6fb2",
               base_stroke="#0d2440", fill=None, missing="#5b6b7d"):
    """Tract map of the county as an inline SVG, colored by the 5-step severity palette.
    highlight: set of tract ids drawn with a thick outline on top."""
    cls = classify(values, worse) if fill is None else {}
    highlight = set(highlight or [])
    feats = tract_geo["features"]
    lats = [y for f in feats for ring in _rings(f["geometry"]) for _, y in ring]
    lat0 = (min(lats) + max(lats)) / 2
    pts = [_project(x, y, lat0) for f in feats for ring in _rings(f["geometry"]) for x, y in ring]
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    scale = width / (maxx - minx)
    height = (maxy - miny) * scale
    paths, tops = [], []
    for f in feats:
        tid = f["properties"]["id"]
        if fill is not None:
            color = fill.get(tid, missing)
        else:
            c = cls.get(tid)
            color = missing if c is None or c != c else PALETTE[int(c)]
        d = ""
        for ring in _rings(f["geometry"]):
            last = None
            seg = []
            for x, y in ring:
                px, py = _project(x, y, lat0)
                pt = (round((px - minx) * scale, 1), round((py - miny) * scale, 1))
                if pt != last:
                    seg.append(f"{pt[0]} {pt[1]}")
                    last = pt
            if len(seg) > 2:
                d += "M" + "L".join(seg) + "Z"
        if d:
            paths.append(f'<path d="{d}" fill="{color}"/>')
            if tid in highlight:
                tops.append(f'<path d="{d}" fill="none"/>')
    return (f'<svg viewBox="0 0 {width} {height:.0f}" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="Map of San Diego County tracts">'
            f'<g stroke="{base_stroke}" stroke-width="0.35">{"".join(paths)}</g>'
            f'<g stroke="{highlight_color}" stroke-width="1.8" stroke-linejoin="round">{"".join(tops)}</g></svg>')


def svg_img(svg, alt):
    """Embed an SVG as an <img> (Streamlit strips inline <svg>, but allows data-URI images)."""
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}"/>'


def _rings(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"][0]]
    return [poly[0] for poly in geom["coordinates"]]


def hero(stats, svg, legend_lo, legend_hi):
    """stats: list of (number, label, css class)."""
    cards = "".join(f'<div class="hp-stat"><div class="n {c}">{n}</div><div class="l">{l}</div></div>'
                    for n, l, c in stats)
    sw = "".join(f'<span class="sw" style="background:{c}"></span>' for c in PALETTE)
    return f"""
<div class="hp-hero">
  <div>
    <div class="hp-eyebrow">San Diego County · Household Living Budget · 2024</div>
    <h1>Nearly half of San Diego County can't afford the basics.</h1>
    <p class="lead">We compared every household's income with what it actually costs to live modestly here:
    rent, childcare, food, transportation, healthcare, internet and taxes. <b>The federal poverty line misses
    most of the families who fall short.</b></p>
  </div>
  <div class="hp-map"><img alt="Map of San Diego County neighborhoods by share of households below budget"
       src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}"/>
    <div class="hp-legend">{legend_lo}&nbsp;{sw}&nbsp;{legend_hi}</div>
    <div class="hp-legend">Share of households below budget, by neighborhood</div>
  </div>
  <div class="hp-stats">{cards}</div>
</div>"""


def compare(poverty, budget, income_example):
    """Poverty line vs living budget for a family of four, as two proportional bars."""
    w_pov = max(poverty / budget * 100, 14)
    w_inc = income_example / budget * 100
    return f"""
<div class="hp-compare">
  <h3>Why the poverty line misses them: a family of four</h3>
  <div class="hp-row"><div class="k">Federal poverty line</div>
    <div class="hp-bar" style="width:{w_pov:.0f}%; background:#8a96a3">${poverty:,.0f}</div></div>
  <div class="hp-row"><div class="k">A family earning</div>
    <div class="hp-bar" style="width:{w_inc:.0f}%; background:#1f6fb2">${income_example:,.0f}</div></div>
  <div class="hp-row"><div class="k">San Diego living budget</div>
    <div class="hp-bar" style="width:100%; background:#b30000">${budget:,.0f}</div></div>
  <div class="hp-note">A family earning ${income_example:,.0f} is nearly <b>{income_example / poverty:.0f}× the poverty line</b>,
  so most aid programs would not count them as in need, yet they are <b>${budget - income_example:,.0f} short</b>
  of what basics cost here every year.</div>
</div>"""


def question(n, ask, big, answer, why, mini=None):
    m = ""
    if mini:
        m = '<div class="hp-mini">' + "".join(f"<div><b>{v}</b><span>{k}</span></div>" for k, v in mini) + "</div>"
    return (f'<div class="hp-q"><span class="hp-badge">{n}</span><span class="hp-ask">{ask}</span></div>'
            f'<div class="hp-big">{big}</div><div class="hp-ans">{answer}</div><div class="hp-why">{why}</div>{m}')
