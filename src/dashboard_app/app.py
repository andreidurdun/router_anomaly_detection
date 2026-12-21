"""The app frame: page setup, sidebar (navigation, documentation, update notice, chart controls)
and the dispatch to the selected page. main() runs on every Streamlit rerun."""
import json
import os
import re

import pandas as pd
import plotly
import streamlit as st

from .data import flow_meta_map, flow_row_index, load_flow_parquet
from .settings import BUILD_TAG, DEF_FLOW_PARQUET, DOC_PDF, OUI_VENDOR_CSV, PIPELINE_STAMP
from .theme import theme_picker
from .vendors import HAVE_NETADDR
from .views.flows import page_kde, page_kde_oui, page_kl
from .views.forecasting import page_sliding
from .views.kl_oui import page_kl_split
from .views.windows import page_oui_router

# ---- experiments, grouped by the QUESTION each one answers (family -> method) ----
FAMILIES = {
    "① Connections (flows)": {
        "q": "Is one connection unusual? Compare it with normal connections.",
        "methods": {
            "KL — distribution distance": (page_kl, "How different its traffic is from the normal baseline."),
            "KDE — density": (page_kde, "How far it sits from the crowd of normal connections."),
            "KL per device maker (OUI)": (page_kl_split, "KL computed separately for each device maker and data split."),
            "KDE per device maker (OUI)": (page_kde_oui, "KDE computed separately for each device maker."),
        }},
    "② Device-maker traffic (windows)": {
        "q": "Did one device maker's traffic on a router change at some moment?",
        "methods": {
            "Windows · KDE / KL": (page_oui_router, "Time windows flagged by an odd-moment (KDE) and/or a "
                                                    "lasting-change (KL) detector; KDE ∩ KL by default."),
        }},
    "③ Forecasting (time series)": {
        "q": "Did the traffic do something a forecast did not expect?",
        "methods": {
            "Sliding-window forecast": (page_sliding, "Predict each bin from its past; flag bins far from the "
                                                      "prediction."),
        }},
}
# pages that compare several flows side by side — the only ones where 'Overlay flows' means anything
FLOW_COMPARE_PAGES = {page_kl, page_kde, page_kl_split, page_kde_oui}

# let wide charts (the many-column grids rendered with show_scroll(fig, fit=False)) scroll sideways
# instead of being squeezed into the page width; keep the Plotly zoom/pan toolbar always visible
# (some Streamlit versions fade it until hover).
PAGE_CSS = ("<style>"
            "div[data-testid='stPlotlyChart']{overflow-x:auto;overflow-y:hidden;}"
            ".modebar,.modebar-container{opacity:1 !important;}"
            "</style>")

ABOUT = (
    "This app looks for **unusual network traffic** on home routers. The pages are grouped by the "
    "**question** they answer; each page has its own *How to read this page* panel at the top.\n\n"
    "**① Connections (flows)** — one connection at a time. Four detectors, four identical pages: table of "
    "possible anomalies → pick one → compare it with its closest normal flows → see where its score sits in "
    "the distribution.\n"
    "- *KL* — how different its traffic distribution is from the normal baseline.\n"
    "- *KDE* — how far it sits from the crowd (density).\n"
    "- *KL per device maker* — KL computed separately for each device maker and split.\n"
    "- *KDE per device maker* — KDE computed separately for each device maker.\n\n"
    "**② Device-maker traffic (windows)** — one router × device maker × direction series, cut into time "
    "windows; shows the windows flagged by KDE (odd moment), KL (lasting change) or both (default).\n\n"
    "**③ Forecasting** — a model predicts each bin from its past (*context*) over the next bins (*horizon*); "
    "bins far from the prediction are flagged.\n\n"
    "**Device maker** = the OUI (first 3 bytes of a MAC address), shown with its **vendor name** ")


def _nav_radio(label, options, captions, key):
    try:
        return st.sidebar.radio(label, options, captions=captions, key=key)
    except TypeError:                       # Streamlit without radio captions
        return st.sidebar.radio(label, options, key=key)


def build_info():
    # build + runtime versions: if you don't see THIS date, the running app is still on old code (wrong
    # path / wrong env / browser cache). The zoom toolbar needs Streamlit >= 1.36 for chart `config`.
    st.sidebar.caption(f"build {BUILD_TAG} · streamlit {st.__version__} · plotly {plotly.__version__}")
    if tuple(int(x) for x in (st.__version__.split(".") + ["0", "0"])[:2]) < (1, 36):
        st.sidebar.warning("Your Streamlit is older than 1.36 — the chart zoom toolbar can't be configured. "
                           "Run the app from the uv venv (newer Streamlit), not the base conda env.")


def navigation():
    """The two-step page picker (question -> method). Returns the page function."""
    family = _nav_radio("What do you want to look at?", list(FAMILIES), [f["q"] for f in FAMILIES.values()],
                        key="nav_family")
    methods = FAMILIES[family]["methods"]
    if len(methods) > 1:
        method = _nav_radio("Method", list(methods), [d for _, d in methods.values()],
                            key="nav_method_" + re.sub(r"\W+", "_", family))
    else:
        method = next(iter(methods))
        st.sidebar.caption(f"Method: **{method}** — {methods[method][1]}")
    return methods[method][0]


def about():
    with st.sidebar.expander("ℹ️ About this dashboard", expanded=False):
        st.markdown(
            ABOUT
            + ("from the IEEE registry (netaddr)" if HAVE_NETADDR else
               "— *install `netaddr` (`uv pip install netaddr`) to get vendor names from the IEEE registry*")
            + (" + a local overrides list" if os.path.exists(OUI_VENDOR_CSV) else "")
            + ". *randomized MAC* = a privacy MAC with no vendor.\n\n"
            "Colours everywhere: **red = possible anomaly**, **blue = normal / actual**; in forecast windows "
            "**grey = context**, **amber = horizon**.")


@st.cache_resource(show_spinner=False)
def _doc_bytes(path, _mtime):       # _mtime: part of the cache key, so an updated PDF is re-read
    with open(path, "rb") as fh:
        return fh.read()


def documentation_button():
    """The user guide (PDF next to dashboard.py); the button hides itself if the file is missing."""
    if os.path.exists(DOC_PDF):
        st.sidebar.download_button("📄 Download documentation", data=_doc_bytes(DOC_PDF, os.path.getmtime(DOC_PDF)),
                                   file_name="dashboard_documentation.pdf", mime="application/pdf",
                                   use_container_width=True,
                                   help="The user guide: every page, control, colour and default of this app (PDF).")


@st.cache_resource(show_spinner=False)
def _stamp_seen():
    return {"mtime": None}


def pipeline_info():
    """Automatic updates: when pipeline.py finishes it touches <project>/.pipeline_stamp; every cached
    table is then dropped once, so all pages show the new data and the new runs."""
    try:
        mt = os.path.getmtime(PIPELINE_STAMP)
    except OSError:
        return None
    seen = _stamp_seen()
    if seen["mtime"] is not None and seen["mtime"] != mt:
        st.cache_data.clear()
        st.cache_resource.clear()
        seen = _stamp_seen()
    seen["mtime"] = mt
    try:
        with open(PIPELINE_STAMP) as fh:
            return json.load(fh)
    except Exception:
        return {"updated": pd.Timestamp(mt, unit="s").isoformat()}


def update_notice():
    info = pipeline_info()
    if info and info.get("updated"):
        try:
            upd = pd.Timestamp(info["updated"]).strftime("%d %b %Y, %H:%M")
        except Exception:
            upd = str(info["updated"])
        st.sidebar.caption(f"🔄 Data updated automatically · last update **{upd}**",
                           help="New router logs are downloaded and the analyses re-run by the pipeline; "
                                "each page shows its newest saved analysis first.")
    if not HAVE_NETADDR:
        st.sidebar.caption("ℹ️ Vendor names need `netaddr` — `uv pip install netaddr` (offline IEEE registry).")


def chart_controls(page_fn):
    """Global chart controls (apply to every chart); read by charts.py through st.session_state."""
    st.sidebar.header("Chart controls")
    st.sidebar.checkbox("Zoom bar on every chart", value=True, key="_zoomall",
                        help="On (default): every chart shows the 'Zoom · slider · Fit · 100%' bar and can be "
                             "scrolled. Off: the forecast/time charts use the faster native in-place charts "
                             "(recommended if the forecast page feels laggy while dragging sliders).")
    st.sidebar.checkbox("Normalize X axis (0–1)", value=False, key="_normx",
                        help="Rescale every chart's X axis to 0–1 (time/position) so series of different "
                             "length line up for shape comparison. Off = real time / values.")
    st.sidebar.checkbox("Normalize Y axis (0–1)", value=False, key="_normy",
                        help="Rescale every chart's Y axis to 0–1 so you compare SHAPE regardless of magnitude. "
                             "Off = real values.")
    if page_fn in FLOW_COMPARE_PAGES:     # overlay only makes sense when comparing several flows
        st.sidebar.checkbox("Overlay flows (compare on one plot)", value=False, key="_overlay",
                            help="Draw the flows on the SAME axes (one plot per channel) with a legend, instead "
                                 "of side-by-side — read the differences directly.")
    # scroll behaviour: Off = wheel scrolls the page; On = wheel zooms the plot under the cursor.
    st.sidebar.checkbox("Zoom with mouse wheel", value=False, key="_scrollzoom",
                        help="Off (default): the wheel scrolls the page; zoom with the bar/toolbar or by dragging a "
                             "box. On: the wheel zooms the plot under the cursor.")


def preload_flow_data():
    """Load the default (1-minute) flow parquet once (cached), so the first flow page doesn't wait for
    the big read. After the cache is warm this is instant; the spinner shows only on a cold start."""
    if os.path.exists(DEF_FLOW_PARQUET):
        with st.spinner("Preloading flow data… (first start only)"):
            try:
                load_flow_parquet(DEF_FLOW_PARQUET)      # shared in-memory table
                flow_row_index(DEF_FLOW_PARQUET)         # conn_id -> rows, so picking a flow is a slice lookup
                flow_meta_map(DEF_FLOW_PARQUET)          # conn_id -> protocol/ports/OUI
            except Exception:
                pass


def main():
    st.set_page_config(layout="wide")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    theme_picker()
    st.sidebar.title("Anomaly dashboards")
    build_info()
    page_fn = navigation()
    about()
    documentation_button()
    update_notice()
    chart_controls(page_fn)
    preload_flow_data()
    st.sidebar.divider()
    page_fn()
