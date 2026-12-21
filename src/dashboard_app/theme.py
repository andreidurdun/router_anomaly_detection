"""Light / dark plot colours.

TH, FONT and MODEBAR are filled IN PLACE by apply() on every rerun (the "Plot theme" radio), so
`from .theme import TH` in another module always sees the current theme.
"""
import streamlit as st

THEMES = {
    "light": dict(
        bg="#ffffff", fg="#111111", grid="#eeeeee", vline="#555555",
        bar_bg="#f2f2f2", bar_fg="#111111", hint="#444444",
        kde="#d62728", kl="#ff7f0e", both="#d6117f", normal="#1f77b4", muted="#cccccc",
        shade_kde="rgba(214,39,40,0.14)", shade_kl="rgba(255,127,14,0.16)",
        shade_both="rgba(214,17,127,0.18)", shade_anom="rgba(214,39,40,0.14)",
        # forecast windows: context (past bins the model sees) vs horizon (bins it predicts) — never red
        ctx_fill="rgba(120,130,145,0.12)", hz_fill="rgba(255,127,14,0.12)", hz_edge="rgba(255,127,14,0.9)",
    ),
    "dark": dict(
        bg="#171614", fg="#e6e6e6", grid="#2f313b", vline="#999999",
        bar_bg="#1e1e1e", bar_fg="#dddddd", hint="#aaaaaa",
        kde="#ff5a5f", kl="#ffa23a", both="#ff3fd0", normal="#4aa3ff", muted="#9aa0a6",
        shade_kde="rgba(255,90,95,0.16)", shade_kl="rgba(255,162,58,0.18)",
        shade_both="rgba(255,63,208,0.24)", shade_anom="rgba(255,90,95,0.16)",
        ctx_fill="rgba(150,160,175,0.14)", hz_fill="rgba(255,162,58,0.16)", hz_edge="rgba(255,162,58,0.9)",
    ),
}
# legend swatches of the forecast context / horizon bands (same in both themes)
CTX_LEG = "rgba(150,160,175,0.55)"
HZ_LEG = "rgba(255,162,58,0.7)"
# KDE ∩ KL window highlight on the full-resolution plot — vivid red band + a solid red frame
HILITE_LINE = "#ff2b2b"                 # the window's own line, in strong red
HILITE_FILL = "rgba(255,43,43,0.16)"    # red shaded band behind it
HILITE_EDGE = "#ff2b2b"                 # red outline framing the band

TH = dict(THEMES["dark"])               # the current theme's colours
FONT = dict(color=TH["fg"], size=10)
# Zoom/pan toolbar styling — the default icons are near-invisible on a dark background, so colour
# them for contrast and keep the bar always shown (see charts.show_scroll + the page CSS).
MODEBAR = dict(orientation="h", bgcolor="rgba(0,0,0,0)", color=TH["fg"], activecolor=TH["kl"])


def detect_theme():
    try:
        t = st.context.theme.type
        if t in ("light", "dark"):
            return t
    except Exception:
        pass
    return None


def apply(name):
    TH.clear()
    TH.update(THEMES[name])
    FONT.update(color=TH["fg"], size=10)
    MODEBAR.update(color=TH["fg"], activecolor=TH["kl"])


def theme_picker():
    """The 'Plot theme' radio at the top of the sidebar; applies the choice."""
    detected = detect_theme()
    options = ["Dark", "Light"] + (["Auto"] if detected else [])
    choice = st.sidebar.radio("Plot theme", options, horizontal=True, index=0)
    apply(detected if choice == "Auto" else choice.lower())
