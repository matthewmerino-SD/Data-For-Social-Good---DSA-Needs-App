"""Small UI helpers shared by pages."""

import streamlit as st


def button_row(options, current, fmt=str, tips=None, key="row"):
    """A wrapping row of separate buttons, each with its own hover tooltip.
    Returns the clicked option or None."""
    tips = tips or {}
    clicked = None
    with st.container(horizontal=True, gap="small"):
        for opt in options:
            if st.button(fmt(opt), key=f"{key}-{opt}", help=tips.get(opt),
                         type="primary" if opt == current else "secondary"):
                clicked = opt
    return clicked


def _pill_css(key):
    k = f".st-key-{key}"
    return f"""<style>
{k} {{gap: 0 !important; flex-wrap: nowrap !important; width: auto !important;}}
{k} > div {{width: auto !important; flex: 0 0 auto !important;}}
{k} button {{border-radius: 0 !important; margin-left: -1px; white-space: nowrap;
             padding: 0.2rem 0.95rem !important; min-height: 2.1rem;}}
{k} > div:first-child button {{border-radius: 999px 0 0 999px !important; margin-left: 0;}}
{k} > div:last-child button {{border-radius: 0 999px 999px 0 !important;}}
{k} > div:only-child button {{border-radius: 999px !important;}}
</style>"""


def pill_group(options, current, fmt=str, tips=None, key="pills"):
    """Connected, rounded ("pill") button group: one joined bar with rounded ends.
    Each option keeps its own hover tooltip. Returns the clicked option or None."""
    tips = tips or {}
    st.html(_pill_css(key))  # styles only this group (scoped by its key)
    clicked = None
    with st.container(horizontal=True, key=key):
        for opt in options:
            if st.button(fmt(opt), key=f"{key}-{opt}", help=tips.get(opt),
                         type="primary" if opt == current else "secondary"):
                clicked = opt
    return clicked
