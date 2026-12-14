"""Tools the chatbot can call to look things up in the processed data (plain pandas)."""

from .config import COMPONENT_LABEL, METRIC, fmt_value

LEVELS = ("county", "puma", "tract")
KEY_METRICS = ["households", "pct_short", "pct_extreme", "pct_hidden", "pct_near_miss",
               "pct_crisis", "median_gap", "median_income", "cost_index", "pct_housing_burden50",
               "share_housing", "share_transp", "share_childcare", "hpi_pctile"]

TOOL_SPECS = [
    {"name": "list_metrics",
     "description": "List every metric key with its label and meaning. Call this if unsure which metric fits a question.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "county_summary",
     "description": "Headline county-wide numbers: households, people, share below budget, hidden need, depth, budget shares.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_area",
     "description": "All key metrics for one area. level is 'puma' or 'tract'. area_id is a 5-digit PUMA code "
                    "(e.g. 07314), an 11-digit tract GEOID (e.g. 06073009510) or a tract number (e.g. 95.10).",
     "input_schema": {"type": "object", "properties": {
         "level": {"type": "string", "enum": ["puma", "tract"]},
         "area_id": {"type": "string"}}, "required": ["level", "area_id"]}},
    {"name": "rank_areas",
     "description": "Rank PUMAs or tracts by a metric. Use ascending=false for highest first. "
                    "within_puma limits tracts to one PUMA. Tracts under 100 households are excluded unless include_small.",
     "input_schema": {"type": "object", "properties": {
         "level": {"type": "string", "enum": ["puma", "tract"]},
         "metric": {"type": "string"},
         "top_n": {"type": "integer", "default": 10},
         "ascending": {"type": "boolean", "default": False},
         "within_puma": {"type": "string"},
         "include_small": {"type": "boolean", "default": False}}, "required": ["level", "metric"]}},
    {"name": "household_types",
     "description": "Households, number short, hidden need and extremely short by household type, county-wide or for one PUMA.",
     "input_schema": {"type": "object", "properties": {"puma": {"type": "string"}}}},
    {"name": "aid_simulation",
     "description": "What-if: aid pays a share (0.25, 0.5, 0.75 or 1.0) of one budget component for every short household. "
                    "Returns cost and how many households move up a tier. component is one of: "
                    + ", ".join(COMPONENT_LABEL.values()) + ". area is 'county' or a PUMA code.",
     "input_schema": {"type": "object", "properties": {
         "component": {"type": "string"}, "coverage": {"type": "number"},
         "area": {"type": "string", "default": "county"}}, "required": ["component", "coverage"]}},
]


def _fmt_row(row, keys):
    out = {}
    for k in keys:
        if k in row.index and row[k] == row[k]:
            m = METRIC.get(k)
            out[k] = fmt_value(row[k], m.fmt) if m else (int(row[k]) if k == "households" else row[k])
    return out


def _resolve(data, level, area_id):
    s = str(area_id).strip()
    table = data.puma if level == "puma" else data.tract
    if level == "puma":
        s = s.replace("PUMA", "").strip().zfill(5)
        return s if s in table.index else None
    if s in table.index:
        return s
    if s.isdigit() and len(s) <= 6:
        s = s.zfill(6)
    elif "." in s:
        a, b = s.split(".", 1)
        s = a.zfill(4) + b.ljust(2, "0")[:2]
    elif s.isdigit():
        s = s.zfill(4) + "00"
    hits = [i for i in table.index if i.endswith(s)]
    return hits[0] if hits else None


def run_tool(data, name, args):
    args = args or {}
    try:
        if name == "list_metrics":
            return [{"key": m.key, "label": m.label, "group": m.group, "meaning": m.description}
                    for m in METRIC.values() if m.key in data.tract.columns or m.key in data.puma.columns]
        if name == "county_summary":
            return data.summary
        if name == "get_area":
            level = args["level"]
            aid = _resolve(data, level, args["area_id"])
            if aid is None:
                return {"error": f"No {level} matching '{args['area_id']}'"}
            row = data.row(level, aid)
            res = {"id": aid, "name": data.name(level, aid), **_fmt_row(row, KEY_METRICS)}
            if level == "tract":
                res["puma"] = row["puma"]
                res["puma_name"] = data.name("puma", row["puma"])
                res["reliable"] = bool(row["reliable"])
            return res
        if name == "rank_areas":
            level, metric = args["level"], args["metric"]
            table = data.puma if level == "puma" else data.tract
            if metric not in table.columns:
                return {"error": f"Unknown metric '{metric}'. Call list_metrics."}
            t = table
            if level == "tract":
                if args.get("within_puma"):
                    t = t[t["puma"] == str(args["within_puma"]).zfill(5)]
                if not args.get("include_small", False):
                    t = t[t["reliable"]]
            t = t.dropna(subset=[metric]).sort_values(metric, ascending=args.get("ascending", False))
            t = t.head(int(args.get("top_n", 10)))
            m = METRIC.get(metric)
            return {"metric": m.label if m else metric, "of_total": int(len(table)), "results": [
                {"rank": i + 1, "id": idx, "name": r["name"],
                 "value": fmt_value(r[metric], m.fmt) if m else r[metric],
                 **({"puma": r["puma"]} if level == "tract" else {})}
                for i, (idx, r) in enumerate(t.iterrows())]}
        if name == "household_types":
            p = args.get("puma")
            h = data.hh_types
            h = h[(h["level"] == "puma") & (h["id"] == str(p).zfill(5))] if p else h[h["level"] == "county"]
            return [{"type": r["hh_type"], "households": int(r["households"]),
                     "pct_short": fmt_value(r["short"] / r["households"], "pct"),
                     "hidden_need_households": int(r["hidden_need"]),
                     "extremely_short_households": int(r["extreme"]),
                     "median_income": fmt_value(r["median_income"], "usd"),
                     "median_budget": fmt_value(r["median_budget"], "usd")} for _, r in h.iterrows()]
        if name == "aid_simulation":
            comp = str(args["component"]).lower()
            label = next((v for k, v in COMPONENT_LABEL.items() if comp in (k, v.lower())), None)
            if not label:
                return {"error": f"Unknown component. Use one of {list(COMPONENT_LABEL.values())}"}
            area = str(args.get("area", "county"))
            level, aid_id = ("county", "06073") if area.lower() == "county" else ("puma", area.zfill(5))
            a = data.aid
            r = a[(a["level"] == level) & (a["id"] == aid_id) & (a["component"] == label)
                  & ((a["coverage"] - float(args["coverage"])).abs() < 1e-9)]
            if r.empty:
                return {"error": "No result: coverage must be 0.25, 0.5, 0.75 or 1.0"}
            r = r.iloc[0]
            return {"component": label, "coverage": f"{float(args['coverage']):.0%}", "area": area,
                    "annual_cost": fmt_value(r["cost_musd"], "musd"),
                    "extremely_short_to_short": int(r["ext_to_short"]),
                    "extremely_short_to_covered": int(r["ext_to_covered"]),
                    "short_to_covered": int(r["short_to_covered"]),
                    "households_moved_up_per_1M": round(float(r["moved_per_musd"]), 1)}
        return {"error": f"Unknown tool {name}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
