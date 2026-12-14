"""Map Explorer: PUMA map -> click a PUMA -> its tracts -> click a tract -> profile."""

import folium
import streamlit as st
from streamlit_folium import st_folium

from src import charts, geo
from src.colors import legend_html
from src.config import GROUPS, METRIC, available_metrics, fmt_value, short_label
from src.data import tiers_for
from src.hoverbox import HoverInfo
from src.mapview import puma_layer, rank_text, tract_layers
from src import segment as sg
from src.state import get_histogram_all, get_markers, get_segment, require_data

data = require_data()
ss = st.session_state
ss.setdefault("map_level", "puma")    # "puma" (county view) or "tract" (inside one PUMA)
ss.setdefault("sel_puma", None)
ss.setdefault("sel_tract", None)
ss.setdefault("map_group", "Need")
ss.setdefault("map_metric", "pct_short")
ss.setdefault("map_basemap", "Streets")
ss.setdefault("map_scale", "Whole county")
ss.setdefault("map_nonce", 0)       # bump to force a fresh map (e.g. after "Back")
ss.setdefault("last_click", None)
OPACITY = 0.55

# Free basemaps (no API key). Esri attribution is required by their terms.
ESRI = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, USGS, NGA, EPA, USDA, NPS"
BASEMAPS = {
    "Topographic": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}", ESRI),
    "Streets": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}", ESRI),
    "Light gray": ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", ESRI),
    "Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                  "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics"),
}
if ss.map_basemap not in BASEMAPS:
    ss.map_basemap = "Streets"


def go_county():
    ss.map_level, ss.sel_puma, ss.sel_tract = "puma", None, None
    ss.map_nonce += 1


def go_puma(pid, tract=None):
    ss.map_level, ss.sel_puma, ss.sel_tract = "tract", pid, tract


def stabilize_ids(element, counter=None):
    """Folium gives every layer a random id, so Streamlit would see a 'new' map on every rerun and
    redraw + re-zoom it. Fixed ids keep the map in place unless something really changed."""
    counter = counter if counter is not None else [0]
    children = getattr(element, "_children", None)
    if not isinstance(children, dict):
        return
    for child in children.values():
        counter[0] += 1
        child._id = f"s{counter[0]}"
        stabilize_ids(child, counter)


# ------------------------------------------------------------------ controls (button rows)
GROUP_TIPS = {
    "Need": "How many households can't cover their basic-needs budget",
    "Depth": "How far below budget households are",
    "Burden": "How much of household income each cost takes",
    "Budget share": "Each cost as a share of the total basic-needs budget",
    "Monthly cost": "Average monthly dollars for each cost",
    "Context": "Income, cost of living and Healthy Places Index, for comparison",
}
SCALE_TIPS = {
    "Whole county": "Tract colors mean the same thing everywhere in the county",
    "This PUMA": "Spread the 5 colors across this PUMA's tracts only, to compare them with each other",
}

metrics = available_metrics(set(data.puma.columns) & set(data.tract.columns))
groups = [g for g in GROUPS if any(m.group == g for m in metrics)]
in_tract_view = ss.map_level == "tract"
if ss.map_group not in groups:
    ss.map_group = groups[0]

st.markdown("### Map Explorer")

# Row 0: which households the map describes (income segment).
# The chart + slider always show; presets move the slider, and dragging it switches to Custom.
seg_ok = sg.available()
FULL = (0, int(sg.RANGE_MAX * 100))
if seg_ok:
    pov = int(round(get_markers()["Poverty line (typical household)"] * 100 / 5) * 5)
    PRESET_RANGE = {sg.ALL: FULL, sg.POV_NM: (pov, int(round(sg.NEAR_MISS * 100)))}
else:
    PRESET_RANGE = {sg.ALL: FULL, sg.POV_NM: FULL}
ss.setdefault("w_seg", sg.ALL)
if ss.w_seg not in sg.PRESETS:      # e.g. an option renamed since the last session
    ss.w_seg = sg.ALL
ss.setdefault("w_range", FULL)
if "pending_preset" in ss:          # set before the widget is drawn (Streamlit rule)
    ss.w_seg = ss.pop("pending_preset")
if ss.get("seg_last") != ss.w_seg and ss.w_seg in PRESET_RANGE:
    ss.w_range = PRESET_RANGE[ss.w_seg]   # a preset was just chosen: move the slider to match

c_seg, c_chart = st.columns([1, 3], gap="medium")
with c_seg:
    preset = st.selectbox(
        "Map includes", sg.PRESETS, key="w_seg", disabled=not seg_ok,
        help="  \n".join(f"**{p}:** {sg.PRESET_HELP[p]}" for p in sg.PRESETS)
        + ("" if seg_ok else "  \n\nRun `python scripts/build_data.py` to enable income segments."))
    seg_note = st.empty()
ss.seg_last = preset
with c_chart:
    chart_slot = st.empty()
    rng = st.slider("Income as % of each household's living budget", FULL[0], FULL[1], step=5,
                    format="%d%%", key="w_range", label_visibility="collapsed", disabled=not seg_ok,
                    help="Drag both ends to pick an income range. 100% = income exactly covers the "
                         "budget; 200% means 200% and above. Dragging switches to Custom.")
if preset != sg.CUSTOM and tuple(rng) != tuple(PRESET_RANGE[preset]):
    ss.pending_preset = sg.CUSTOM    # user dragged the slider away from the preset
    ss.seg_last = sg.CUSTOM          # keep the dragged range
    st.rerun()

lo, hi = rng[0] / 100, rng[1] / 100
if not seg_ok:
    seg_note.caption(f"**{int(data.summary['households']):,}** households · "
                     f"**{int(data.summary['people']):,}** people")
elif preset == sg.ALL:
    chart_slot.plotly_chart(charts.segment_hist(get_histogram_all(), get_markers(), 0.0, sg.RANGE_MAX),
                            use_container_width=True, config={"displayModeBar": False})
    seg_note.caption(f"**{int(data.summary['households']):,}** households · "
                     f"**{int(data.summary['people']):,}** people")
else:
    seg, n_hh, n_ppl, hist = get_segment(preset, lo, hi)
    chart_slot.plotly_chart(charts.segment_hist(hist, get_markers(), lo, hi),
                            use_container_width=True, config={"displayModeBar": False})
    if seg is None:
        seg_note.warning("No households in this range. Showing all households.")
    else:
        data = seg
        seg_note.caption(f"**{n_hh:,}** households ({n_hh / int(data.summary['households']):.0%}) · "
                         f"**{n_ppl:,}** people")
if preset != sg.CUSTOM:
    lo, hi = 0.0, sg.RANGE_MAX       # presets don't depend on the slider
seg_key = f"{preset}-{lo}-{hi}"

# Row 1: category bar on its own full-width row (native control, never scrolls sideways)
DROPDOWN_GROUPS = {"Burden": "Burden type", "Monthly cost": "Cost type", "Context": "Context measure"}
group = st.segmented_control(
    "Category", groups, default=ss.map_group, key="w_group", width="stretch",
    help="  \n".join(f"**{g}:** {GROUP_TIPS.get(g, '')}" for g in groups))
group = group or ss.map_group
if group != ss.map_group:
    ss.map_group = group
    ss.map_metric = next(m.key for m in metrics if m.group == group)

options = [m.key for m in metrics if m.group == ss.map_group]
if ss.map_metric not in options:
    ss.map_metric = options[0]

# Row 2: the chosen category's options take the row; map type sits at the far right
c_met, c_base = st.columns([5, 1], gap="medium", vertical_alignment="bottom")
with c_met:
    if ss.map_group in DROPDOWN_GROUPS:
        choice = st.selectbox(DROPDOWN_GROUPS[ss.map_group], options, index=options.index(ss.map_metric),
                              format_func=short_label, key=f"w_dd_{ss.map_group}",
                              help=GROUP_TIPS.get(ss.map_group))
    else:
        choice = st.pills(f"{ss.map_group} measure", options, default=ss.map_metric, format_func=short_label,
                          key=f"w_metric_{ss.map_group}",
                          help="  \n".join(f"**{short_label(k)}:** {METRIC[k].description}" for k in options))
    ss.map_metric = choice or ss.map_metric
mkey = ss.map_metric
metric = METRIC[mkey]

with c_base:
    ss.map_basemap = st.selectbox("Map type", list(BASEMAPS), index=list(BASEMAPS).index(ss.map_basemap),
                                  key="w_base", help="Background map style")

crumb = ["San Diego County"]
if in_tract_view:
    crumb.append(data.name("puma", ss.sel_puma))
if ss.sel_tract:
    crumb.append(data.name("tract", ss.sel_tract))
b1, b2, b3 = st.columns([3, 2.1, 1.1], gap="small", vertical_alignment="center")
b1.markdown(f"**{metric.label}** <span style='color:#666'>· {' › '.join(crumb)}</span>",
            unsafe_allow_html=True)
if in_tract_view:
    with b2:  # a simple on/off switch: compact, never needs a scroll bar
        within = st.toggle("Compare within PUMA", value=(ss.map_scale == "This PUMA"), key="w_within",
                           help="Off: tract colors are ranked against the whole county, so a color means "
                                "the same thing everywhere.  \nOn: the 5 colors are spread across this "
                                "PUMA's tracts only, to compare them with each other.")
        ss.map_scale = "This PUMA" if within else "Whole county"
    with b3:
        if st.button("Reset", key="reset", icon=":material/restart_alt:",
                     help="Clear the selection and zoom back out to all PUMAs", use_container_width=True):
            go_county()
            st.rerun()
scale = ss.map_scale

# ------------------------------------------------------------------ the map (full width)
tiles, attr = BASEMAPS[ss.map_basemap]
m = folium.Map(location=[32.9, -116.9], zoom_start=9, tiles=tiles, attr=attr, control_scale=True)
highlight = folium.FeatureGroup(name="Selected tract")  # updates in place, no redraw

if not in_tract_view:
    # County view: PUMAs only. Tracts appear after a PUMA is clicked.
    fc, bounds, legend_items = puma_layer(data, metric)
    folium.GeoJson(
        fc, name="PUMAs",
        style_function=lambda f: {"fillColor": f["properties"]["color"], "color": "#2b3a55",
                                  "weight": 1.6, "fillOpacity": OPACITY},
        highlight_function=lambda f: {"weight": 4, "color": "#1f4e9c"},
    ).add_to(m)
    hint = "Hover over a PUMA to see its value. Click it to zoom into its tracts."
else:
    main, context, outline, bounds, legend_items = tract_layers(
        data, metric, ss.sel_puma, None, relative_to_puma=(scale == "This PUMA"))
    folium.GeoJson(
        context, name="Neighbouring tracts",
        style_function=lambda f: {"fillColor": "#ffffff", "color": "#888", "weight": 0.6, "fillOpacity": 0.25},
        highlight_function=lambda f: {"weight": 2, "color": "#555"},
    ).add_to(m)
    folium.GeoJson(
        main, name="Tracts",
        style_function=lambda f: {"fillColor": f["properties"]["color"], "color": "#666",
                                  "weight": 0.7, "fillOpacity": OPACITY + 0.1},
        highlight_function=lambda f: {"weight": 3, "color": "#1f4e9c"},
    ).add_to(m)
    folium.GeoJson(
        outline, name="PUMA boundary",
        style_function=lambda f: {"fill": False, "color": "#1f2a44", "weight": 3},
    ).add_to(m)
    hint = ("Hover over a tract to see its value. Click it for its profile below. "
            "White tracts belong to neighbouring PUMAs: click one to jump there.")
    if ss.sel_tract:
        sel = [f for f in main["features"] if f["properties"]["id"] == ss.sel_tract]
        if sel:
            folium.GeoJson({"type": "FeatureCollection", "features": sel},
                           style_function=lambda f: {"fill": False, "color": "#1f6fb2", "weight": 5}
                           ).add_to(highlight)

HoverInfo(metric.label, hint=hint).add_to(m)  # fixed info box, top-right of the map
m.fit_bounds(geo.to_folium_bounds(bounds))
m._id = "dsgmap"
stabilize_ids(m)
stabilize_ids(highlight, [1000])

map_key = f"map-{ss.map_level}-{ss.sel_puma}-{mkey}-{scale}-{ss.map_basemap}-{seg_key}-{ss.map_nonce}"
if ss.get("map_key_seen") != map_key:  # a fresh map has no clicks yet
    ss.map_key_seen, ss.last_click = map_key, None
out = st_folium(m, key=map_key, height=430, use_container_width=True,
                feature_group_to_add=highlight, returned_objects=["last_active_drawing"])
st.markdown(legend_html(legend_items, "Darker = more severe (5 equal-count groups)"), unsafe_allow_html=True)

# ------------------------------------------------------------------ handle clicks (each click once)
clicked = (out or {}).get("last_active_drawing") or {}
props = clicked.get("properties") or {}
kind, cid = props.get("kind"), props.get("id")
if cid and (kind, cid) != ss.last_click:
    ss.last_click = (kind, cid)
    if kind == "puma":
        go_puma(cid)
        st.rerun()
    elif kind == "tract" and cid != ss.sel_tract:
        ss.sel_tract = cid
        st.rerun()
    elif kind == "context" and props.get("puma"):
        go_puma(props["puma"], cid)
        st.rerun()


# ------------------------------------------------------------------ analytics below the map
def kpis(row):
    cols = st.columns(6)
    items = [("Households", f"{int(row['households']):,}"),
             ("Below budget", fmt_value(row["pct_short"], "pct")),
             ("Extremely short", fmt_value(row["pct_extreme"], "pct")),
             ("Hidden need", fmt_value(row["pct_hidden"], "pct")),
             ("Median shortfall", fmt_value(row.get("median_gap"), "usd")),
             ("Median income", fmt_value(row["median_income"], "usd"))]
    for col, (label, val) in zip(cols, items):
        col.metric(label, val)
    if "hpi_pctile" in row and row["hpi_pctile"] == row["hpi_pctile"]:
        st.caption(f"Healthy Places Index percentile: **{row['hpi_pctile']:.0f}** (higher = healthier)")


st.divider()
if ss.sel_tract:
    level, aid = "tract", ss.sel_tract
elif in_tract_view:
    level, aid = "puma", ss.sel_puma
else:
    level, aid = "county", None
row = data.row(level, aid)

h1, h2 = st.columns([5, 1.4])
h1.subheader(data.name(level, aid))
if level == "tract":
    h1.caption(f"In {data.name('puma', ss.sel_puma)} · GEOID {aid}")
    if h2.button("← Back to PUMA", use_container_width=True):
        ss.sel_tract = None
        st.rerun()
    if not bool(row["reliable"]):
        st.warning("Fewer than 100 households: treat these numbers as unreliable.")
if level != "county":
    st.markdown(f"**{metric.label}:** {fmt_value(row[mkey], metric.fmt)} "
                f"<span style='color:#666'>· {rank_text(data, level, aid, metric)}</span>",
                unsafe_allow_html=True)
kpis(row)

NOBAR = {"displayModeBar": False}
c_left, c_right = st.columns(2, gap="large")
with c_left:
    st.plotly_chart(charts.tier_bar(tiers_for(data, level, aid)), use_container_width=True, config=NOBAR)
    st.plotly_chart(charts.budget_bar(row), use_container_width=True, config=NOBAR)
with c_right:
    if level == "county":
        st.plotly_chart(charts.ranking_bar(data.puma, mkey, title=f"PUMAs by {metric.label.lower()}"),
                        use_container_width=True, config=NOBAR)
    else:
        pid = aid if level == "puma" else ss.sel_puma
        t = data.tract[data.tract["puma"] == pid]
        cols = ["name", mkey] + [c for c in ["pct_short", "households"] if c != mkey]
        table = t[cols].sort_values(mkey, ascending=(metric.worse == "low"))
        shown = table.copy()
        for c in cols[1:]:
            if c in METRIC and METRIC[c].fmt == "pct":
                shown[c] = shown[c] * 100  # show 54.6 rather than 0.546
        num_fmt = {"pct": "%.1f%%", "usd": "$%.0f", "musd": "$%.1fM", "ratio": "%.2f", "idx": "%.0f", "num": "%.0f"}
        st.markdown(f"**Tracts in {data.name('puma', pid)}** (click a row to open it)")
        event = st.dataframe(
            shown, hide_index=True, use_container_width=True, height=520,
            on_select="rerun", selection_mode="single-row", key=f"tbl-{pid}-{mkey}-{ss.sel_tract}",
            column_config={
                "name": "Tract",
                mkey: st.column_config.NumberColumn(metric.label[:30], format=num_fmt.get(metric.fmt)),
                "pct_short": st.column_config.NumberColumn("Below budget", format="%.1f%%"),
                "households": st.column_config.NumberColumn("Households", format="%d")})
        rows = event.selection.rows if event and hasattr(event, "selection") else []
        if rows and table.index[rows[0]] != ss.sel_tract:
            ss.sel_tract = table.index[rows[0]]
            st.rerun()
