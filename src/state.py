"""Streamlit glue: cached data loading and a guard shown when data is missing."""

import streamlit as st

from . import data as data_mod


@st.cache_resource(show_spinner="Loading data...")
def get_data():
    return data_mod.load_all()


def require_data():
    """Return AppData, or show setup steps and stop the page."""
    missing = data_mod.missing_files()
    if missing:
        st.error("The app's data files are missing. From the app folder, run:")
        st.code("python scripts/build_data.py --raw path/to/san_diego_ca_hlb_hackathon_2024_20260811.csv\n"
                "python scripts/make_mock_boundaries.py      # placeholder map shapes\n"
                "python scripts/fetch_boundaries.py          # real shapes (needs internet + geopandas)",
                language="bash")
        st.caption("Missing: " + ", ".join(p.name for p in missing))
        st.stop()
    d = get_data()
    if d.geo_is_mock:
        st.sidebar.warning("Map is using placeholder shapes. Run `python scripts/fetch_boundaries.py` "
                           "for real tract and PUMA boundaries.", icon=":material/map:")
    return d


# ------------------------------------------------------------------ income segments
@st.cache_resource(show_spinner="Loading household data for income segments...")
def get_households():
    from . import segment
    return segment.load_households(get_data().tract["puma"])


@st.cache_resource(show_spinner=False)
def get_markers():
    from . import segment
    return segment.markers(get_households())


@st.cache_resource(max_entries=16, show_spinner="Recalculating the map for this income range...")
def get_segment(preset, lo, hi):
    """Returns (segmented AppData or None if empty, households, people, histogram)."""
    from . import segment
    hh = get_households()
    m = segment.segment_mask(hh, preset, lo, hi)
    n_hh = int(m.sum())
    n_ppl = int(hh.loc[m, "hh_size"].sum()) if n_hh else 0
    seg = segment.segment_data(get_data(), hh, m) if n_hh else None
    return seg, n_hh, n_ppl, segment.histogram(hh, m)


@st.cache_resource(show_spinner=False)
def get_histogram_all():
    from . import segment
    hh = get_households()
    return segment.histogram(hh, segment.segment_mask(hh, segment.ALL))


@st.cache_resource(show_spinner="Preparing the charts...")
def get_story():
    """Numbers behind the Home page charts and the Insights key takeaways."""
    from . import story
    d = get_data()
    return story.compute(get_households(), d.tract, d.county)
