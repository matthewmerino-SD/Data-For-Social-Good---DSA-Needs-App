"""Insights: charts on who, where, what drives need, how deep, and geography."""

import streamlit as st

from src import charts, story
from src.config import METRIC, available_metrics
from src.state import get_households, get_story, require_data

data = require_data()
names = data.puma["name"].to_dict()
NOBAR = {"displayModeBar": False}

st.title("Insights")
st.subheader("Key takeaways")
st.html(story.takeaways_html(story.takeaways(get_story(), get_households())))
st.subheader("By the numbers")
st.html(story.wow_html(story.wow_facts(get_households())))
tab1, tab2, tab3, tab4, tab5, tab7, tab6 = st.tabs(["Who is missed", "Where", "What drives it", "How deep",
                                                   "Geography", "Neighborhood types", "Robustness check"])

with tab1:
    st.markdown("**Who falls short of the budget but above the poverty cutoffs funders use?**")
    h = data.hh_types[data.hh_types["level"] == "county"]
    st.plotly_chart(charts.hh_type_bar(h), use_container_width=True, config=NOBAR)
    show = h[["hh_type", "households", "short", "hidden_need", "extreme", "median_income", "median_budget"]].copy()
    show["pct_short"] = (show["short"] / show["households"] * 100).round(1)
    N = st.column_config.NumberColumn
    st.dataframe(show.sort_values("hidden_need", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"hh_type": st.column_config.TextColumn("Household type", width="medium"),
                                "households": N("Households", width="small"),
                                "short": N("Below budget", width="small"), "hidden_need": N("Hidden need", width="small"),
                                "extreme": N("Extremely short", width="small"),
                                "pct_short": N("% below budget", format="%.1f%%", width="small"),
                                "median_income": N("Median income", format="$%.0f", width="small"),
                                "median_budget": N("Median budget", format="$%.0f", width="small")})

with tab2:
    st.markdown("**Where is the need, and which places look fine on poverty measures?**")
    opts = [m.key for m in available_metrics(data.puma.columns)]
    k = st.selectbox("Rank PUMAs by", opts, format_func=lambda x: METRIC[x].label,
                     index=opts.index("pct_short"))
    st.plotly_chart(charts.ranking_bar(data.puma, k), use_container_width=True, config=NOBAR)
    t = data.tract[data.tract["reliable"]]
    st.plotly_chart(charts.scatter(t, "below_225fpl", "pct_short",
                                   "Each dot is a tract: the further above the line, the more hidden need",
                                   diagonal=True), use_container_width=True, config=NOBAR)
    st.caption("See the **Hidden Need vs HPI** page for the comparison with the Healthy Places Index.")

with tab3:
    st.markdown("**Which costs drive the budget in each place?**")
    st.plotly_chart(charts.budget_mix_by_area(data.puma), use_container_width=True, config=NOBAR)
    t = data.tract[data.tract["reliable"]]
    st.plotly_chart(charts.scatter(t, "cost_index", "pct_short",
                                   "Cost of place vs need: expensive tracts are not the neediest"),
                    use_container_width=True, config=NOBAR)
    st.caption("Cost index = budget for the same 2-adult, 2-kid family in each tract (county median = 100). "
               "Need tracks income more than cost.")

with tab4:
    st.markdown("**Are many households slightly short, or fewer severely short?**")
    tl = data.tiers[data.tiers["level"] == "puma"]
    st.plotly_chart(charts.tier_stack_by_area(tl, names), use_container_width=True, config=NOBAR)
    t = data.tract[data.tract["reliable"]]
    st.plotly_chart(charts.scatter(t, "pct_short", "pct_extreme",
                                   "Wide vs deep need: right = many short, top = many severely short"),
                    use_container_width=True, config=NOBAR)
    st.caption("Wide but shallow need suits cash aid; deep need suits intensive services.")

with tab5:
    st.markdown("**Does the geography you choose change the story?**")
    t = data.tract[data.tract["reliable"]]
    spread = t.groupby("puma")["pct_short"].agg(["min", "max", "mean"]).join(data.puma[["name", "pct_short"]])
    spread["range"] = spread["max"] - spread["min"]
    spread = spread.sort_values("range", ascending=False)
    st.markdown(f"Across PUMAs the share below budget ranges from **{data.puma['pct_short'].min():.0%} to "
                f"{data.puma['pct_short'].max():.0%}**, but across tracts from **{t['pct_short'].min():.0%} to "
                f"{t['pct_short'].max():.0%}**. Averages over large areas hide the extremes.")
    show = spread[["name", "pct_short", "min", "max", "range"]].copy()
    for c in ["pct_short", "min", "max", "range"]:
        show[c] = (show[c] * 100).round(1)
    st.dataframe(show, hide_index=True, use_container_width=True, height=38 + 35 * len(show) + 2, column_config={
        "name": "PUMA", "pct_short": st.column_config.NumberColumn("PUMA average", format="%.1f%%"),
        "min": st.column_config.NumberColumn("Lowest tract", format="%.1f%%"),
        "max": st.column_config.NumberColumn("Highest tract", format="%.1f%%"),
        "range": st.column_config.NumberColumn("Spread (points)", format="%.1f")})
    st.caption("ZIP code comparison: add a tract-to-ZIP crosswalk (see analysis/dsg_model_by_geography.py).")


with tab6:
    r = story.load_robustness()
    if r is None:
        st.info("Run `python scripts/robustness.py` once (needs scikit-learn) to create the robustness results.")
    else:
        checks = [r["baseline"]] + [x["odds_ratio"] for x in r["specs"][1:]] + \
                 [x["odds_ratio"] for x in r["income_bands"] + r["adults"] + r["regions"] if x["odds_ratio"]]
        n_up = sum(v > 1 for v in checks)
        b, m = r["bootstrap"], r["ml"]
        st.html(story.TAKEAWAY_CSS + f"""<div class="kt-grid">
<div class="kt"><div class="n">{n_up} of {len(checks)}</div><div class="h">checks find that children aged 4 to 11 raise the
odds of being missed</div><div class="t">We reran the model by income level, by region, by number of adults and with
different inputs. The effect points the same way {'every time' if n_up == len(checks) else 'almost every time'}.</div></div>
<div class="kt"><div class="n">×{b['low']:.2f} to ×{b['high']:.2f}</div><div class="h">range for the main result
when we resample the data</div><div class="t">{b['draws']} random resamples of 150,000 households. The effect never
drops to ×1.0 (no effect), so it isn't a fluke of one sample.</div></div>
<div class="kt"><div class="n">×{m['implied_odds_ratio']:.2f}</div><div class="h">effect found by a machine learning
model that makes no assumptions about its shape</div><div class="t">Gradient boosting on the same inputs agrees on the
direction and finds an even larger effect. It is only slightly better at picking out individual households (score
{m['auc_gb']:.2f} vs {m['auc_lr']:.2f}), so without income the limit is the data, not the method.</div></div>
</div>""")

        st.markdown("#### 1. Does the effect hold at every income level and household setup?")
        st.caption("Each dot is the same logistic regression run on a different slice of households or with different "
                   "inputs. Right of the black line (×1.0) means each child aged 4 to 11 raises the odds of being "
                   "missed. The orange dot and shaded band are the main result and its resampling range.")
        st.plotly_chart(story.chart_robust_checks(r), use_container_width=True, config=NOBAR)
        bands = {x["label"]: x for x in r["income_bands"]}
        flat = [x["label"] for x in r["income_bands"] if not x["odds_ratio"]]
        st.markdown(
            "**How to read the income rows:** inside each income band, households earn about the same, so the "
            "comparison is between similar-income families with and without children aged 4 to 11. Here the effect "
            f"is **much larger (×{min(x['odds_ratio'] for x in r['income_bands'] if x['odds_ratio']):.1f} to "
            f"×{max(x['odds_ratio'] for x in r['income_bands'] if x['odds_ratio']):.1f})** than the county-wide "
            f"×{r['baseline']:.2f}: at the same income, a child's added food, childcare and housing costs are often what "
            "pushes a family below its budget. "
            + (f"Bands not shown ({', '.join(flat).lower()}) have almost no variation to test: nearly everyone just "
               "above 225% of the poverty line is missed, and almost no one above 700% is." if flat else ""))

        c1, c2 = st.columns([1.1, 1], gap="large")
        with c1:
            st.markdown("#### 2. Does it hold in every region?")
            st.caption(f"The model run separately in each of the 22 areas (PUMAs). County-wide result: "
                       f"×{r['baseline']:.2f}.")
            st.plotly_chart(story.chart_robust_regions(r), use_container_width=True, config=NOBAR)
        with c2:
            st.markdown("#### 3. Machine learning check")
            st.caption(f"{m['model']}: it finds its own patterns and interactions instead of assuming one fixed "
                       "effect. We asked it what happens to each household's chance of being missed if it had one "
                       "more child aged 4 to 11.")
            st.plotly_chart(story.chart_robust_ml(r), use_container_width=True, config=NOBAR)
            st.markdown(f"On average the chance goes from **{m['p_before']:.1%} to {m['p_after']:.1%}** (implied "
                        f"odds ×{m['implied_odds_ratio']:.2f}), the same direction as the logistic regression and a "
                        f"little larger. {m['share_increase']:.0%} of households see their chance go up. The first "
                        f"child adds the most.")
        st.caption("Method: households with at least one adult; 'missed' means income below the living budget but at "
                   "or above 225% of the 2024 poverty guideline. Children aged 4 to 11 = preschoolers (4-5) plus "
                   "school-age children (6-11). Unpenalized logistic regression with region dummies unless noted. "
                   "Script: scripts/robustness.py.")


with tab7:
    c, cl = story.load_clusters()
    if c is None:
        st.info("Run `python scripts/clusters.py` once (needs scikit-learn) to create the neighborhood types.")
    else:
        from src import home
        st.markdown("**Five kinds of neighborhoods, each needing a different kind of help.** A clustering model "
                    "(k-means) grouped every neighborhood with 100+ households by its need and cost profile: how "
                    "many are short and how deeply, hidden need, income, cost of living, which costs dominate and "
                    "how many young children live there.")
        st.html(story.type_cards_html(c))
        a, b = st.columns([1, 1.25], gap="large")
        with a:
            st.markdown("#### Where each type is")
            colors = {t["key"]: t["color"] for t in c["types"]}
            fill = {tid: colors[k] for tid, k in cl.items()}
            svg = home.county_svg(data.tract_geo, None, fill=fill, missing="#e5e7eb", base_stroke="#ffffff")
            legend = "".join(f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px">'
                             f'<span style="width:11px;height:11px;border-radius:3px;background:{t["color"]}"></span>'
                             f'{t["name"]}</span>' for t in c["types"])
            st.html(f'<div style="text-align:center">{home.svg_img(svg, "Map of neighborhood types")}</div>'
                    f'<div style="font-size:.82rem;color:#3d4651;line-height:1.9;margin-top:6px">{legend}'
                    f'<span style="color:#6b7280">Gray: fewer than 100 households</span></div>'
                    '<style>img[alt="Map of neighborhood types"]{width:100%;max-width:520px;height:auto}</style>')
        with b:
            st.markdown("#### Need vs. hidden need, by type")
            st.caption("Each dot is a neighborhood. Working-family neighborhoods sit highest on hidden need even "
                       "though deep-need neighborhoods have more households short overall.")
            st.plotly_chart(story.chart_types_scatter(data.tract, c["types"], cl), use_container_width=True,
                            config=NOBAR)
        st.markdown("#### How the types compare")
        st.caption("Red cells are above the county average, blue below; darker means further from average.")
        st.html(story.types_table_html(c))
        pick = st.selectbox("List the neighborhoods of one type", [t["key"] for t in c["types"]],
                            format_func=lambda k: next(t["name"] for t in c["types"] if t["key"] == k),
                            key="nt_pick")
        T = data.tract.join(cl.rename("type"), how="inner")
        T = T[T["type"] == pick].sort_values("pct_short", ascending=False)
        show = T[["name", "puma", "households", "pct_short", "pct_hidden", "median_income"]].copy()
        show["puma"] = show["puma"].map(names)
        show[["pct_short", "pct_hidden"]] *= 100
        N = st.column_config.NumberColumn
        st.dataframe(show, hide_index=True, use_container_width=True, height=min(420, 38 + 35 * len(show) + 2),
                     column_config={"name": st.column_config.TextColumn("Neighborhood", width="small"),
                                    "puma": st.column_config.TextColumn("Area", width="medium"),
                                    "households": N("Households", format="%d", width="small"),
                                    "pct_short": N("Below budget", format="%.0f%%", width="small"),
                                    "pct_hidden": N("Hidden need", format="%.0f%%", width="small"),
                                    "median_income": N("Median income", format="$%.0f", width="small")})
        st.caption(f"Method: k-means with {c['k']} clusters on {len(c['features'])} standardized neighborhood "
                   f"measures ({c['tracts']} neighborhoods with 100+ households). Types are fairly stable: rerunning "
                   f"on random 80% samples gives the same grouping (adjusted Rand index {c['stability_ari']:.2f}, "
                   f"where 1 is identical). They blend into each other at the edges (silhouette "
                   f"{c['silhouette']:.2f}), so read them as broad profiles, not hard categories. "
                   "Script: scripts/clusters.py.")
