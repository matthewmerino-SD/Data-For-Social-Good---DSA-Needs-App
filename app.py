"""
San Diego Needs Assessment app.

Run:  streamlit run app.py
"""

import runpy
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="San Diego Needs Assessment", page_icon=":material/map:", layout="wide")

ROOT = Path(__file__).resolve().parent

# Resource Finder: one sidebar link per cost type, all drawn by views/resource_finder.py
RESOURCE_TOPICS = [
    ("food", "Food", ":material/restaurant:"),
    ("housing", "Housing", ":material/home_work:"),
    ("childcare", "Childcare", ":material/child_care:"),
    ("healthcare", "Healthcare", ":material/medical_services:"),
    ("transport", "Transportation", ":material/directions_bus:"),
    ("all", "All resources", ":material/travel_explore:"),
]


def _resource_page(topic):
    def page():
        st.session_state["rf_topic"] = topic
        runpy.run_path(str(ROOT / "views" / "resource_finder.py"), run_name="__main__")
    page.__name__ = f"resources_{topic}"
    return page


resource_pages = [st.Page(_resource_page(k), title=t, icon=i, url_path=f"resources-{k}")
                  for k, t, i in RESOURCE_TOPICS]

pages = {
    "Explore": [
        st.Page("views/overview.py", title="Home", icon=":material/home:", default=True),
        st.Page("views/map_explorer.py", title="Map Explorer", icon=":material/map:"),
        st.Page("views/insights.py", title="Insights", icon=":material/insights:"),
        st.Page("views/hidden_need.py", title="Hidden Need vs HPI", icon=":material/visibility:"),
    ],
    "Resource Finder": resource_pages,
    "Tools": [
        st.Page("views/aid_simulator.py", title="Aid Simulator", icon=":material/volunteer_activism:"),
        st.Page("views/ask_data.py", title="Ask the Data", icon=":material/chat:"),
    ],
    "About": [
        st.Page("views/methods.py", title="Models & Methods", icon=":material/model_training:"),
        st.Page("views/methodology.py", title="Data & Definitions", icon=":material/menu_book:"),
    ],
}

st.markdown("""<style>
[data-testid="stMetricValue"] {font-size: 1.45rem;}
[data-testid="stMetricValue"] > div {overflow: visible; text-overflow: clip;}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; white-space: normal;}
.block-container {padding-top: 3rem; padding-bottom: 1rem;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {padding: 0.2rem 0.8rem; min-height: 2.1rem;}
[data-testid="stVerticalBlock"] {gap: 0.55rem;}
h1 {padding-bottom: 0.2rem;}
[data-testid="stButtonGroup"] > div {flex-wrap: wrap; overflow-x: visible;}
/* long button labels wrap instead of being cut off */
[data-testid^="stBaseButton"] {height: auto;}
[data-testid^="stBaseButton"] p {white-space: normal; text-overflow: clip; overflow-wrap: anywhere; line-height: 1.3;}
/* Sidebar menu */
[data-testid="stSidebar"] [data-testid="stPageLink"] a {padding: 0.15rem 0.5rem; border-radius: 8px;}
.nav-head {font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: #6b7280; font-weight: 700;
  margin: 0.9rem 0 0.1rem 0.5rem;}
/* Resource Finder dropdown stands out */
.st-key-nav_resources [data-testid="stExpander"] details {border: none;}
.st-key-nav_resources summary {background: linear-gradient(135deg,#145c43,#1f7a58); border-radius: 10px;
  padding: 0.45rem 0.75rem;}
.st-key-nav_resources summary, .st-key-nav_resources summary p, .st-key-nav_resources summary span,
.st-key-nav_resources summary svg {color: #fff !important; fill: #fff !important; font-weight: 700;}
.st-key-nav_resources summary:hover {filter: brightness(1.1);}
.st-key-nav_resources [data-testid="stExpanderDetails"] {padding: 0.3rem 0 0.2rem 0.6rem;
  border-left: 3px solid #1f7a58; margin: 0.3rem 0 0 0.6rem;}
</style>""", unsafe_allow_html=True)

current = st.navigation(pages, position="hidden")
on_resources = str(getattr(current, "url_path", "")).startswith("resources-")

with st.sidebar:
    st.markdown("### San Diego Needs Assessment")
    st.caption("USD MSBA × Data Science Alliance")
    for section, plist in pages.items():
        if section == "Resource Finder":
            with st.expander("Resource Finder", expanded=on_resources, icon=":material/travel_explore:",
                             key="nav_resources"):
                for p in plist:
                    st.page_link(p)
        else:
            st.html(f'<div class="nav-head">{section}</div>')
            for p in plist:
                st.page_link(p)

current.run()
