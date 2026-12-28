"""dashboard_base.py — the shared part of the dashboard (dashboard.py): settings, help texts, colours
and charts, data readers.

* Settings: where the data and results are, and what each page opens on. The project folder is fixed
  on the server and never shown or editable in the app; override it with $ANOMALY_ROOT (no code edit).
  BUILD_TAG: bump each delivery so you can confirm the running app is the new code.
* Help texts: plain-language help shown on the pages (for first-time users) and the colour legend.
* Colours: light / dark plot colours. TH, FONT and MODEBAR are filled IN PLACE by apply() on every
  rerun (the "Plot theme" radio), so `from dashboard_base import TH` always sees the current theme.
* Charts: the Zoom frame, global Normalize X / Y, the modebar, score distributions.
* Data: cached readers for CSVs, run configs and the per-flow signal parquets; saved analyses
  ("runs"): listing, readable names and the run picker in the sidebar; OUI -> vendor (device maker)
  name:
  1. overrides CSV (columns: oui, vendor) — for local names / corrections; path in $OUI_VENDOR_CSV,
     default <project>/data/oui_vendors.csv (optional)
  2. the IEEE registry bundled with the `netaddr` package (offline, no network needed)
  3. locally-administered MACs -> "randomized MAC"; anything else -> "unknown vendor"
"""
import functools
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components


# ==================================================================================================
# Settings: where the data and results are, and what each page opens on
# ==================================================================================================
BUILD_TAG = "2026-12-28d"   # bump each delivery so you can confirm the running app is the new code

# ----------------------------------------------------------------------------
# Project paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = os.environ.get("ANOMALY_ROOT", "/mnt/anomaly_detection")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "parquet")   # holds the parquet files below
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

DEF_KL_RUNS = os.path.join(RESULTS_DIR, "anomaly_kl")          # anomaly_kl.py
DEF_KDE_RUNS = os.path.join(RESULTS_DIR, "kde")                # kde_anomaly.py
DEF_SPLIT_RUNS = os.path.join(RESULTS_DIR, "anomaly_kl_oui")   # anomaly_kl_oui.py (each run has split*/scores_all.csv)
DEF_KDE_OUI_RUNS = os.path.join(RESULTS_DIR, "kde_oui")        # kde_anomaly.py --per-oui
DEF_OUI_RUNS = os.path.join(RESULTS_DIR, "oui_router")         # oui_router_anomaly.py
DEF_SLIDING_RUNS = os.path.join(RESULTS_DIR, "sliding")        # forecast_sliding_anomaly.py
DEF_PROFILE_RUNS = os.path.join(RESULTS_DIR, "profile")        # tools/data_profile.py (the ④ Data page)

DEF_WINDOWS_PARQUET = os.path.join(DATA_DIR, "oui_windows.parquet")     # device-maker window signal
DEF_FLOW_PARQUET = os.path.join(DATA_DIR, "new_data_aggregated_60s.parquet")
# the per-flow signal lives in a parquet whose BIN must match the run that produced the scores
FLOW_PARQUET_BY_BIN = {
    "1min": "new_data_aggregated_60s.parquet", "60s": "new_data_aggregated_60s.parquet",
    "1m": "new_data_aggregated_60s.parquet", "1t": "new_data_aggregated_60s.parquet",
    "5min": "new_data_aggregated_5min.parquet", "300s": "new_data_aggregated_5min.parquet",
    "5m": "new_data_aggregated_5min.parquet", "5t": "new_data_aggregated_5min.parquet",
}
DEFAULT_WIN_CHANNELS = ["packet_count", "bytes", "n_conns"]

# OUI -> vendor overrides (optional CSV with columns oui,vendor)
OUI_VENDOR_CSV = os.environ.get("OUI_VENDOR_CSV") or os.path.join(PROJECT_ROOT, "data", "oui_vendors.csv")
# written by pipeline.py when it finishes; the dashboard reloads its data when it changes
PIPELINE_STAMP = os.path.join(PROJECT_ROOT, ".pipeline_stamp")
# user guide offered by the "Download documentation" button (next to dashboard.py)
DOC_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_documentation.pdf")

# ----------------------------------------------------------------------------
# What each page shows when it opens
# ----------------------------------------------------------------------------
# conn_id prefix of the flow a page opens on (falls back to the first item if not in the run)
DEFAULT_PICK = {
    "kl": "d62e8cdf9a60_61923_179103731",
    "kde": "cc8f82e759c1_243_17916855726",
    "kloui": "66a6571d7f32_77479_179121413",
}
DEFAULT_FORECAST_SERIES = ("d62e8cdf9a60_147062_1791180733422", "packet_count")   # (connection, target)
DEFAULT_N_NORMALS = 10
# Saved analyses ("runs") are picked by NAME only — no server paths are shown or editable in the app.
# Every run gets a readable name AUTOMATICALLY (data granularity · flows · run number · date, see
# data.run_label); RUN_LABELS only overrides it. Each page opens on DEFAULT_RUN if set, else on the run
# that contains the page's DEFAULT_PICK flow, else on the newest run.
RUN_LABELS = {
    "1min_new_data_reg-packet_count_pca16_af5_seed0_run2": "1-minute data",
    "5min_new_data_reg-packet_count_pca16_af5_seed0_run3": "5-minute data",
}
# Per-run defaults, matched by what the run IS (data granularity + minimum flow duration in minutes), so
# they keep working whatever the run folder is called. The FIRST rule of a page is also the run it opens on.
RUN_DEFAULTS = {
    "kl": [
        ("5-minute", 10, "22101113e3ce_40412_179091940"),   # 5-min data, flows ≥ 10 min (b2): SSDP — opens first
        ("5-minute", 60, "01f4384397ff_925802_17918775"),   # 5-min data, flows ≥ 1 h  (b12): DNS
    ],
}
DEFAULT_RUN = {
    # "kl": "<run folder name>", "kde": "...", "kloui": "...", "windows": "...",
}

NO_RUN_MSG = "No saved analysis is available for this page yet."


# ==================================================================================================
# Plain-language help shown on the pages and the shared colour legend
# ==================================================================================================
HELP = {
    "oui_router": (
        "**What this page shows.** Traffic is grouped into *series* = one **router × device-maker (OUI) × "
        "direction**. Each series is cut into time **windows**, and two independent detectors score every window:\n\n"
        "- **KDE** — flags a window that looks **isolated / atypical** compared with the other windows of the same "
        "series (an unusual moment).\n"
        "- **KL** — flags a window where the behaviour **shifted and stayed different** from the rest of the series "
        "(a sustained change).\n"
        "- **KDE ∩ KL** — windows both detectors agree on (strongest signal).\n\n"
        "**How to read it.** Every method is included. On the full-resolution plot only **KDE ∩ KL** is switched "
        "on by default; click **KDE** / **KL** in the plot legend to show all the windows of that method (the "
        "shared ones included). **Red = flagged by both** (always on top), **violet = KDE**, **orange = KL**. Pick a window in "
        "*Inspect a window* to see it up close, and compare each method's score distribution at the bottom."
    ),
    "kl_flows": (
        "**What this page shows.** Whole **flows** whose overall behaviour differs most from the normal baseline, "
        "measured by **KL divergence** (a “how different is this distribution” score — higher = more different).\n\n"
        "**How to read it.** The table lists the flagged flows (most different first). Pick one and the app draws it "
        "(**red**) next to its **closest normal flows** (**blue**) — if the red curve looks clearly different from the "
        "blue ones, that's the anomaly."
    ),
    "kde_flows": (
        "**What this page shows.** Whole **flows** that look **unlike the bulk of normal traffic**, measured by a "
        "**density** score (KDE): normal traffic sits in crowded regions; unusual flows sit where few others do "
        "(higher “unusualness” = more alone).\n\n"
        "**How to read it.** Pick a flagged flow (**red**) and compare it with its nearest normal flows (**blue**)."
    ),
    "kl_split": (
        "**What this page shows.** The KL difference score `D_i`, computed **separately for each device maker "
        "(OUI)** and data **split** — a flow is compared only with "
        "flows of the same kind of device.\n\n"
        "**How to read it.** Same layout as the other flow pages: pick a possible anomaly (**red**) and it is drawn "
        "above the **normal flows of the same device maker and split** that came closest to the threshold "
        "(**blue**). Below, the distribution of `D_i` shows how far above the threshold it is."
    ),
    "kde_oui": (
        "**What this page shows.** The KDE density score, computed **separately for each device maker (OUI)** "
        "(and, in runs analysed by flow length, for each length group): a flow is flagged when it sits far from "
        "the other flows **of the same kind of device**.\n\n"
        "**How to read it.** Same layout as the other flow pages: pick a possible anomaly (**red**) and compare it "
        "with its nearest normal flows of the same device maker (**blue**)."
    ),
    "sliding": (
        "**What this page shows.** A **forecasting** detector: a time-series model predicts what each bin *should* be "
        "from its recent history, and a bin is flagged when the **actual** value is far from the **forecast** / "
        "outside its predicted range.\n\n"
        "**Context and horizon.** The model is shown the **context** = the last *C* bins of the past (grey band), "
        "and forecasts the **horizon** = the next *H* bins (amber band). Only horizon bins are compared with the "
        "forecast, so an anomaly can only be flagged inside a horizon.\n\n"
        "**Representations (windowing)** — how each series is cut for the model:\n"
        "- **causal (sliding)** — a context window slides along; the model forecasts a short horizon just after it, "
        "again and again. Best coverage of the series.\n"
        "- **chunks (no sliding)** — the series is cut into disjoint long windows; the tail of each is forecast from "
        "the rest.\n"
        "- **full (no sliding)** — one window per series: the whole series minus the last few bins is the context, and "
        "only those last bins are forecast.\n\n"
        "Pick the data too: **flow 1-min / 5-min** (per connection) or **oui×router** (aggregated).\n\n"
        "**Methods (m0–m5)** — six ways of deciding “too far” from the forecast:\n"
        "- **m0** — the actual value is **outside the prediction band**.\n"
        "- **m1** — the error is **unusually large vs its own history** (expanding z-score).\n"
        "- **m2** — the **normalized error** (error ÷ the series' value range) is too big.\n"
        "- **m3** — the error is **far above the typical error** so far (expanding MAE ratio).\n"
        "- **m4** — same idea on **percentage** error (expanding MAPE, with a floor for near-zero values).\n"
        "- **m5** — **m0 and m2** together (outside the band *and* a big normalized error).\n"
        "- **consensus** — a bin flagged only where **all** chosen methods agree (intersection).\n\n"
        "**Views.** *Whole series* = the full timeline with anomalies marked. *Windows* = zoom into one window: "
        "**blue** = actual over the **grey context** and the **amber horizon**, **red ○** = anomalies (horizon only)."
    ),
    "data": (
        "**What this page shows.** The newest **data profile**: what is in the data files the analyses read — how "
        "many rows, flows, routers and device makers, missing and zero values, the distribution of each channel, "
        "time coverage and collection gaps, flow **lengths** (per duration interval and per length group, also as "
        "they would be at **other bin sizes**), protocols and ports, the same counts **without the HTTP / QUIC "
        "flows** (ports 80 and 443), and the packet store.\n\n"
        "**How to read it.** Pick a part (Overview, 5-minute flows, 1-minute flows, device-maker series and windows, "
        "packet store) and, for the flow files, a section. Hover a bar for its exact count. The profile is made on "
        "the server with `python src/tools/data_profile.py` and is not updated by the hourly pipeline; "
        "**Full report** downloads the same profile as a stand-alone HTML page."
    ),
}


def page_help(key):
    md = HELP.get(key)
    if md:
        with st.expander("ℹ️ How to read this page", expanded=False):
            st.markdown(md)


def color_legend(kind="flows"):
    """One shared colour legend, shown the same way on every page so the colours always mean the
    same thing: red = possible anomaly, blue = normal / actual, orange = forecast."""
    if kind == "forecast":
        st.caption("🔵 **blue = actual (real series)**  ·  🔴 **red ○ = possible anomaly**")
    elif kind == "windows":
        st.caption("🟥 **red = KDE ∩ KL** (both detectors) · 🟪 **violet = KDE** (atypical moment) · "
                   "🟧 **orange = KL** (sustained change) · 🔵 blue = the series. On the plot only KDE ∩ KL is "
                   "on by default — click the others in the plot legend.")
    else:   # flows
        st.caption("🔴 **red = possible anomaly**  ·  🔵 **blue = normal flow** (reference for comparison)")


def flow_features_help():
    """Shared explainer for the per-flow channel plots (KL / KDE / split pages)."""
    with st.expander("What am I looking at?  (the flow feature channels)", expanded=False):
        st.markdown(
            "Each small plot is **one connection (flow) over time**; each column is one **feature channel**:\n"
            "- **packet_count** — packets per time bin (how busy the flow is).\n"
            "- **mean_packet_size** — average packet size in the bin, in bytes (small+frequent vs large+rare).\n"
            "- **mean_iat** — mean inter-arrival time between packets, in seconds (spacing / burstiness).\n"
            "- **std_packet_size** — how much the packet sizes vary inside the bin (0 = all packets the same size).\n"
            "- **fwd_… / bwd_…** — the same split by direction (forward = client→server, backward = server→client).\n\n"
            "Compare the **red** (possible-anomaly) flow against the **blue** normal flows next to it: a real "
            "anomaly looks different in shape or level from the normal ones.")


# what 'region_id' means on each flow page (shown under the table and as the column's tooltip)
REGION_HELP = {
    "kde": ("**region_id** — the group of similar possible anomalies this flow belongs to. The flows are "
            "flagged first (by their density score); only then are the flagged flows grouped by how alike "
            "they are. **0, 1, 2, …** = group number (just a label, not a ranking); **−1** = a possible "
            "anomaly that is not like enough to the others to form a group (a group needs at least 5 flows). "
            "The group does not decide whether a flow is flagged."),
    "kl": ("**region_id** — the group of similar flows this flow belongs to. Here the group IS what gets "
           "tested: a flow is a possible anomaly because its whole group differs from the normal traffic. "
           "The number is just a label (the order of the groups is given by region_rank)."),
}


# ==================================================================================================
# Plot colours (light / dark theme) and showing charts
# ==================================================================================================
# ==================================================================================================
# Plot colours (light / dark theme)
# ==================================================================================================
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
# them for contrast and keep the bar always shown (see show_scroll below + the page CSS).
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


# ==================================================================================================
# Showing charts
# ==================================================================================================
PLOT_CFG = {"displaylogo": False, "displayModeBar": True}

# st.fragment: a decorated block re-runs ONLY itself when its own widgets change, instead of re-running
# the whole page. Big win for sliders/toggles. Fall back to a no-op decorator on older Streamlit.
_FRAGMENT = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)


def fragment(fn):
    return _FRAGMENT(fn) if _FRAGMENT else fn


def _cfg(scroll=None):
    c = dict(PLOT_CFG)
    c["scrollZoom"] = bool(st.session_state.get("_scrollzoom", False)) if scroll is None else scroll
    return c


def _style_modebar(fig):
    try:
        fig.update_layout(modebar=MODEBAR)
    except Exception:
        pass
    return fig


def _zoom_frame_html(inner, w, h, view_h):
    """Wrap a wide chart in a 'Zoom' bar (slider / Fit / 100% / Ctrl·Cmd+scroll) at the top-left, over a
    scrollable viewport. Lets you shrink a many-column grid to fit the window or zoom into it — the
    control the dashboard used before the native charts. Pure HTML/JS, rendered via components.html."""
    css = ("<style>"
           ".zwrap{font-family:-apple-system,Segoe UI,Roboto,sans-serif;}"
           ".zbar{display:flex;align-items:center;gap:8px;padding:4px 8px;color:__FG__;font-size:12px;"
           "background:__BG__;border-bottom:1px solid __GRID__;}"
           ".zbar input[type=range]{width:150px;accent-color:__ACC__;}"
           ".zbar button{cursor:pointer;border:1px solid __GRID__;background:transparent;color:__FG__;"
           "border-radius:4px;padding:1px 9px;font-size:12px;}"
           ".zbar button:hover{border-color:__FG__;}"
           ".zbar .hint{opacity:.55;margin-left:4px;}"
           ".zscroll{overflow:auto;width:100%;height:__VH__px;background:__BG__;}"
           ".zcontent{transform-origin:top left;}"
           "</style>")
    body = ("<div class='zwrap'><div class='zbar'><span>Zoom</span>"
            "<input id='zr' type='range' min='25' max='300' step='5' value='100'>"
            "<span id='zp' style='min-width:38px'>100%</span>"
            "<button id='zf'>Fit</button><button id='z1'>100%</button>"
            "<span class='hint'>pinch or Ctrl/Cmd + scroll over the plot</span></div>"
            "<div class='zscroll' id='zs'><div id='zz' style='width:__W__px;height:__H__px;'>"
            "<div class='zcontent' id='zc' style='width:__W__px;height:__H__px;'>__INNER__</div>"
            "</div></div></div>"
            "<script>(function(){var W=__W__,H=__H__,z=1;"
            "var zc=document.getElementById('zc'),zz=document.getElementById('zz'),"
            "zs=document.getElementById('zs'),zr=document.getElementById('zr'),zp=document.getElementById('zp');"
            "function apply(nz){z=Math.max(0.25,Math.min(3,nz));zc.style.transform='scale('+z+')';"
            "zz.style.width=(W*z)+'px';zz.style.height=(H*z)+'px';"
            "zp.textContent=Math.round(z*100)+'%';zr.value=Math.round(z*100);}"
            "zr.addEventListener('input',function(){apply(zr.value/100);});"
            "document.getElementById('z1').addEventListener('click',function(){apply(1);});"
            "document.getElementById('zf').addEventListener('click',function(){apply((zs.clientWidth-2)/W);});"
            "zs.addEventListener('wheel',function(e){if(e.ctrlKey||e.metaKey){e.preventDefault();"
            "apply(z*(e.deltaY<0?1.1:0.9));}},{passive:false});apply(1);})();</script>")
    html = css + body
    for k, v in {"__FG__": TH["fg"], "__BG__": TH["bg"], "__GRID__": TH["grid"], "__ACC__": TH["normal"],
                 "__VH__": str(int(view_h)), "__W__": str(int(w)), "__H__": str(int(h))}.items():
        html = html.replace(k, v)
    return html.replace("__INNER__", inner)   # inner last, so it is never scanned for tokens


def _apply_norm(fig, prenorm=False):
    """Global Normalize-X / Normalize-Y (sidebar): rescale each axis's data to 0–1 so any chart can be
    read by SHAPE regardless of magnitude or duration. Per-axis, so traces that share an axis (actual /
    forecast / band) stay aligned; shapes & fixed ranges on a normalized axis are rescaled/cleared too.
    `prenorm=True` skips figures their own plot function already normalized (the flow grids)."""
    nx = bool(st.session_state.get("_normx", False))
    ny = bool(st.session_state.get("_normy", False))
    if prenorm or not (nx or ny):
        return fig

    def _tonum(v):
        a = np.asarray(v)
        if a.dtype.kind == "M":
            return a.astype("datetime64[ns]").astype("float64")
        try:
            return a.astype("float64")
        except Exception:
            return None

    def _scalar(v):
        if v is None:
            return None
        if isinstance(v, (int, float, np.integer, np.floating)):
            return float(v)
        try:
            return float(pd.Timestamp(v).value)      # datetime-like -> ns
        except Exception:
            try:
                return float(v)
            except Exception:
                return None

    for which, on in (("x", nx), ("y", ny)):
        if not on:
            continue
        groups = {}
        for tr in fig.data:
            v = getattr(tr, which, None)
            if v is None:
                continue
            ax = getattr(tr, which + "axis", None) or which
            groups.setdefault(ax, []).append(tr)
        for ax, trs in groups.items():
            nums = {id(t): _tonum(getattr(t, which)) for t in trs}
            arrs = [n for n in nums.values() if n is not None and n.size]
            if not arrs:
                continue
            allv = np.concatenate(arrs)
            allv = allv[np.isfinite(allv)]
            if allv.size == 0:
                continue
            lo, hi = float(allv.min()), float(allv.max())
            if hi <= lo:
                continue
            rng = hi - lo
            for t in trs:
                n = nums[id(t)]
                if n is not None:
                    setattr(t, which, (n - lo) / rng)
            for sh in (fig.layout.shapes or []):              # rescale data-coord shapes on this axis
                if getattr(sh, which + "ref", None) == ax:
                    for attr in (which + "0", which + "1"):
                        s = _scalar(getattr(sh, attr, None))
                        if s is not None:
                            setattr(sh, attr, (s - lo) / rng)
            for an in (fig.layout.annotations or []):
                if getattr(an, which + "ref", None) == ax:
                    s = _scalar(getattr(an, which, None))
                    if s is not None:
                        setattr(an, which, (s - lo) / rng)
            axid = ("xaxis" if which == "x" else "yaxis") + (ax[1:] if len(ax) > 1 else "")
            try:                                              # drop fixed range / datetime ticks
                fig.layout[axid].update(range=None, autorange=True, tickformat=None, type="linear")
            except Exception:
                pass
    return fig


def show_scroll(fig, fit=True, prenorm=False):
    # fit=True  -> NATIVE Streamlit plotly chart stretched to the page width (fast, updates in place).
    # fit=False -> the figure keeps its OWN width inside a 'Zoom' frame (slider / Fit / 100% / Ctrl+scroll)
    #              that can scroll sideways. Needed for the many-column grids (native squeezes them).
    # "Zoom bar on every chart" (sidebar) forces the Zoom frame for ALL charts so the controls are the
    # same everywhere; turn it off to get the fast native charts back on the interactive forecast page.
    if st.session_state.get("_zoomall", True):
        fit = False
    _apply_norm(fig, prenorm)       # global Normalize X / Normalize Y (skipped for pre-normalized grids)
    cfg = _cfg()
    cfg["responsive"] = bool(fit)
    _style_modebar(fig)
    if fit:
        try:
            fig.update_layout(autosize=True, width=None)
        except Exception:
            pass
        try:
            st.plotly_chart(fig, use_container_width=True, theme=None, config=cfg)
        except TypeError:
            st.plotly_chart(fig, use_container_width=True, config=cfg)
        return
    # wide grid: a 'Zoom' bar (slider / Fit / 100% / Ctrl·Cmd+scroll) over a scrollable viewport, so you
    # can shrink the whole grid to fit the window or zoom in. plotly.js is loaded from CDN by the
    # viewer's browser (the dashboard is opened in a normal browser, so this is available).
    w = int(getattr(fig.layout, "width", None) or 1200)
    h = int(getattr(fig.layout, "height", None) or 500)
    inner = fig.to_html(include_plotlyjs="cdn", full_html=False, config=cfg)
    view_h = min(h, 640)
    components.html(_zoom_frame_html(inner, w, h, view_h), height=view_h + 48, scrolling=False)


def fmt_dur(td):
    """Human-readable duration from a Timedelta / timedelta64 (e.g. '2h 35m', '1d 4h')."""
    try:
        secs = int(float(pd.Timedelta(td).total_seconds()))
    except Exception:
        return "?"
    if secs <= 0:
        return "0m"
    d, rem = divmod(secs, 86400)
    h, rem = divmod(rem, 3600)
    m, _ = divmod(rem, 60)
    parts = []
    if d:
        parts.append(f"{d}d")
    if h:
        parts.append(f"{h}h")
    if m or not parts:
        parts.append(f"{m}m")
    return " ".join(parts)


def show(fig):
    # route through show_scroll so inspect charts get the same controls (Zoom bar / modebar + normalize)
    show_scroll(fig)


def sync_x(fig):
    """Link the X zoom/pan of EVERY subplot to the first one: zoom (box, scroll, double-click reset) on any
    feature and all the other features of the same series follow."""
    for k in [k for k in fig.layout if k.startswith("xaxis")]:
        if k != "xaxis":
            fig.layout[k].matches = "x"
    return fig


def pretty(ch):
    return (ch.replace("packet_count", "pkts").replace("packet_size", "pkt_size")
              .replace("mean_", "avg_").replace("fwd_", "fwd ").replace("bwd_", "bwd "))


def score_dist_fig(values, flagged, label, thr=None, thr_label=None, sel=None, sel_label="selected",
                   title=None, nbins=60, height=330, width=None, flag_color=None, flag_name="possible anomaly"):
    """Distribution of an anomaly score: normal values (blue) and flagged values (red) as overlaid
    histograms on the SAME bins, a red rug under the axis so even a single flagged value is visible,
    a dashed threshold line and a solid marker for the currently selected item.
    Heavy-tailed positive scores (e.g. D_i spanning several decades) are binned on log10 automatically."""
    v = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    f = np.asarray(flagged, dtype=bool) if flagged is not None else np.zeros(len(v), bool)
    ok = np.isfinite(v)
    v, f = v[ok], f[ok]
    if v.size == 0:
        return None
    pos = v[v > 0]
    use_log = bool(v.size and (v > 0).all() and pos.size > 5 and
                   np.nanpercentile(pos, 99) / max(np.nanpercentile(pos, 1), 1e-300) > 300)
    tx = (lambda a: np.log10(a)) if use_log else (lambda a: a)
    x = tx(v)
    edges = np.histogram_bin_edges(x, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    width_b = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0
    hn, _ = np.histogram(x[~f], bins=edges)
    ha, _ = np.histogram(x[f], bins=edges)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=centers, y=hn, width=width_b, marker_color=TH["normal"], opacity=0.75,
                         name=f"normal ({int((~f).sum()):,})",
                         hovertemplate="%{y} normal<extra></extra>"))
    if f.any():
        fig.add_trace(go.Bar(x=centers, y=ha, width=width_b, marker_color=flag_color or TH["kde"], opacity=0.9,
                             name=f"{flag_name} ({int(f.sum()):,})",
                             hovertemplate=f"%{{y}} {flag_name}<extra></extra>"))
        # rug: one tick per flagged value under the axis (a single anomaly is otherwise an invisible bar)
        fig.add_trace(go.Scatter(x=x[f], y=np.zeros(int(f.sum())), mode="markers", yaxis="y2",
                                 marker=dict(symbol="line-ns-open", size=12, color=flag_color or TH["kde"],
                                             line=dict(width=1.5)),
                                 showlegend=False, hoverinfo="skip"))
    shapes, anns = [], []
    if thr is not None and np.isfinite(thr) and (not use_log or thr > 0):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=tx(thr), x1=tx(thr), y0=0, y1=1,
                           line=dict(color=flag_color or TH["kde"], width=1.6, dash="dash")))
        anns.append(dict(x=tx(thr), y=1, xref="x", yref="paper", yanchor="bottom", showarrow=False,
                         text=thr_label or "threshold", font=dict(size=10, color=flag_color or TH["kde"])))
    if sel is not None and np.isfinite(sel) and (not use_log or sel > 0):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=tx(sel), x1=tx(sel), y0=0, y1=1,
                           line=dict(color=TH["fg"], width=2)))
        anns.append(dict(x=tx(sel), y=0.92, xref="x", yref="paper", xanchor="left", showarrow=False,
                         text=f" ◀ {sel_label}", font=dict(size=10, color=TH["fg"])))
    xaxis = dict(title=(f"{label}  (log scale)" if use_log else label), showgrid=True, gridcolor=TH["grid"],
                 linecolor=TH["grid"], tickfont=dict(size=9, color=TH["fg"]))
    if use_log:
        k0, k1 = int(np.floor(x.min())), int(np.ceil(x.max()))
        ks = list(range(k0, k1 + 1))
        xaxis.update(tickvals=ks, ticktext=[f"1e{k}" for k in ks])
    fig.update_layout(
        barmode="overlay", bargap=0, height=height, width=width, shapes=shapes, annotations=anns,
        xaxis=xaxis,
        yaxis=dict(title="count", showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"],
                   tickfont=dict(size=9, color=TH["fg"]), domain=[0.1, 1]),
        yaxis2=dict(domain=[0, 0.08], visible=False, range=[-1, 1]),
        paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT,
        margin=dict(l=55, r=20, t=60, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0, font=dict(size=10)),
        title=dict(text=title or f"Distribution of {label}", x=0, xanchor="left", xref="paper",
                   y=1, yanchor="top", yref="container", pad=dict(t=6), font=dict(size=12, color=TH["fg"])))
    return fig


def render_score_distribution(values, flagged, label, thr=None, thr_label=None, sel=None,
                              sel_label="selected", title=None, flag_color=None, flag_name="possible anomaly"):
    """Draw the distribution + a one-line summary (where the selected item ranks)."""
    v = pd.to_numeric(pd.Series(values), errors="coerce")
    fig = score_dist_fig(v, flagged, label, thr=thr, thr_label=thr_label, sel=sel, sel_label=sel_label,
                         title=title, flag_color=flag_color, flag_name=flag_name)
    if fig is None:
        st.caption(f"No {label} values to plot.")
        return
    show(fig)
    vv = v.dropna().to_numpy()
    bits = [f"{len(vv):,} values", f"median {np.median(vv):.3g}", f"max {np.max(vv):.3g}"]
    if thr is not None and np.isfinite(thr):
        bits.append(f"{thr_label or 'threshold'} {thr:.3g}")
    if sel is not None and np.isfinite(sel) and len(vv):
        pct = 100.0 * float((vv < sel).mean())
        bits.append(f"**{sel_label}: {sel:.3g} — higher than {pct:.1f}% of values**")
    st.caption(" · ".join(bits))


# ==================================================================================================
# Reading results and data files, saved analyses (runs), OUI -> vendor names
# ==================================================================================================
def map_unique(series, fn):
    """series.map(fn) evaluated once per DISTINCT value (OUIs repeat a lot: 100k rows, a few hundred OUIs)."""
    u = pd.unique(series)
    return series.map(dict(zip(u, (fn(x) for x in u))))


def as_bool(v):
    """'True' / '1' / '1.0' -> True (flag columns read from CSV)."""
    return str(v).strip().lower() in ("true", "1", "1.0")


def resolve_parquet(data_dir, preferred_path, patterns=None):
    """The data parquet a page uses, chosen automatically (no sidebar widget, no paths shown): the
    run's own file if it exists, else the first file in the data folder matching `patterns`."""
    if preferred_path and os.path.exists(preferred_path):
        return preferred_path
    for pat in (patterns or ["*.parquet"]):
        hits = sorted(glob.glob(os.path.join(data_dir, pat)))
        if hits:
            return hits[0]
    return preferred_path


def flag_mask(sc):
    """A boolean 'flagged as anomaly' mask, whatever the method's column is."""
    for col in ("anomaly", "survivor", "sig_anomaly"):
        if col in sc.columns:
            s = sc[col]
            if s.dtype == object:
                return s.map(as_bool).astype(bool)
            return s.astype(bool)
    return pd.Series(False, index=sc.index)


def fast_read_csv(path, **kw):
    """pandas.read_csv with the multi-threaded pyarrow parser (several× faster on big results files);
    falls back to the default parser if pyarrow can't handle the file."""
    try:
        return pd.read_csv(path, engine="pyarrow", **kw)
    except Exception:
        return pd.read_csv(path, **kw)


@st.cache_resource(show_spinner=False)
def read_csv_cached(path):
    # shared read-only frame (cache_data would deserialize a fresh copy on every rerun)
    return fast_read_csv(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_config(run_folder):
    f = os.path.join(run_folder, "run_config.json")
    try:
        return json.load(open(f)) if os.path.exists(f) else {}
    except Exception:
        return {}


def config_channels(cfg, default=("packet_count",)):
    ch = cfg.get("channels")
    if isinstance(ch, list):
        return [str(c) for c in ch]
    if isinstance(ch, str) and ch:
        return [c.strip() for c in ch.split(",") if c.strip()]
    return list(default)


def resolve_flow_parquet(cfg):
    """The correct per-flow signal parquet for this run: the exact file it embedded if run_config
    recorded it, else the aggregated file whose BIN matches (results depend on the data's bin)."""
    feat = cfg.get("features_file") or cfg.get("csv") or ""
    if feat:
        return feat if os.path.isabs(feat) else os.path.join(PROJECT_ROOT, feat.lstrip("./"))
    name = FLOW_PARQUET_BY_BIN.get(str(cfg.get("bin", "")).lower().strip())
    return os.path.join(PROJECT_ROOT, "data", "parquet", name) if name else DEF_FLOW_PARQUET


# ----------------------------------------------------------------------------
# The per-flow signal parquets (new_data_aggregated_*.parquet)
# ----------------------------------------------------------------------------
def read_parquet_rows(path, columns, key, values):
    """Only the rows whose `key` column is in `values`, read batch by batch with pyarrow's filter (row groups
    whose min/max can't match are skipped), so the whole file never sits in memory. The flow parquets are
    written router by router, so a conn_id's rows sit in that router's row groups. `columns` must exist."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    dset = ds.dataset(path, format="parquet")
    typ = dset.schema.field(key).type
    vals = pa_array([str(v) for v in values], typ)
    tbl = dset.to_table(columns=columns, filter=pc.field(key).isin(vals))
    return tbl.to_pandas()


def pa_array(values, typ):
    """The (string) keys as an arrow array of the column's type, so isin() compares like with like."""
    import pyarrow as pa
    arr = pa.array(list(values), type=pa.string())
    try:
        return arr.cast(typ)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        return arr


def _parquet_cols(path):
    import pyarrow.parquet as pq
    return set(pq.ParquetFile(path).schema_arrow.names)


@st.cache_resource(show_spinner=False)
def flow_meta_map(path, cids):
    """conn_id -> protocol/src_port/dst_port/oui (one row per conn_id) for the given conn_ids only (a tuple,
    so it is part of the cache key). Reads only those columns and only those flows' rows, in batches, so it
    stays small however big the flow parquet grows; used to annotate flows and forecast series."""
    want = ["conn_id", "protocol", "src_port", "dst_port", "oui"]
    try:
        cols = [c for c in want if c in _parquet_cols(path)]
    except Exception:
        return pd.DataFrame()
    if "conn_id" not in cols or not len(cids):
        return pd.DataFrame()
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    dset = ds.dataset(path, format="parquet")
    vals = pa_array(sorted({str(c) for c in cids}), dset.schema.field("conn_id").type)
    parts = []
    for batch in dset.to_batches(columns=cols, filter=pc.field("conn_id").isin(vals)):
        if batch.num_rows:      # keep one row per conn_id per batch: memory ~ number of flows asked for
            parts.append(batch.to_pandas().drop_duplicates("conn_id"))
    if not parts:
        return pd.DataFrame(columns=cols[1:])
    d = pd.concat(parts, ignore_index=True)
    return d.drop_duplicates("conn_id").astype({"conn_id": str}).set_index("conn_id")


FLOW_COLS = ["conn_id", "datetime", "packet_count", "fwd_packet_count", "bwd_packet_count",
             "fwd_mean_packet_size", "bwd_mean_packet_size", "fwd_mean_iat", "bwd_mean_iat",
             "fwd_std_packet_size", "bwd_std_packet_size", "fwd_max_iat", "bwd_max_iat",
             "protocol", "src_port", "dst_port"]


def load_flow_rows(path, cids):
    """The rows of the given flows from the flow parquet (only the columns the flow plots use), with the
    derived total_* columns, sorted by flow and time. The file is never loaded whole: it now holds every
    router's data and does not fit in memory."""
    try:
        cols = [c for c in FLOW_COLS if c in _parquet_cols(path)]
    except Exception:
        cols = None
    if not cols or "conn_id" not in cols:
        return pd.DataFrame(columns=["conn_id", "datetime"])
    df = read_parquet_rows(path, cols, "conn_id", cids)
    df["datetime"] = pd.to_datetime(df["datetime"])
    pkt = "packet_count"
    if pkt in df.columns:
        df["total_packet_count"] = df[pkt]
    if all(c in df.columns for c in ["fwd_mean_packet_size", "fwd_packet_count", "bwd_mean_packet_size", "bwd_packet_count"]):
        df["total_mean_packet_size"] = np.where(
            df[pkt] > 0, (df["fwd_mean_packet_size"].fillna(0) * df["fwd_packet_count"].fillna(0) +
                          df["bwd_mean_packet_size"].fillna(0) * df["bwd_packet_count"].fillna(0)) / df[pkt], 0)
    if all(c in df.columns for c in ["fwd_mean_iat", "bwd_mean_iat"]):
        df["total_mean_iat"] = df[["fwd_mean_iat", "bwd_mean_iat"]].mean(axis=1, skipna=True).fillna(0)
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    df["conn_id"] = df["conn_id"].astype(str)
    return df.sort_values(["conn_id", "datetime"], kind="stable").reset_index(drop=True)


def row_index(df):
    """conn_id -> (first_row, end_row) in a frame sorted by conn_id."""
    ids = df["conn_id"].to_numpy()
    if not len(ids):
        return {}
    cut = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(ids)]
    return dict(zip(ids[starts].tolist(), zip(starts.tolist(), ends.tolist())))


@st.cache_data(show_spinner=False, max_entries=64)
def get_flow_frames(parquet_path, cids, channels, bin_freq="1min"):
    """Cached: per-flow frames for the given conn_ids, read from the parquet for just these flows.
    Keyed on path + cids + channels + bin (all cheap to hash)."""
    cids = [str(c) for c in cids]
    df = load_flow_rows(parquet_path, cids)
    return _flow_frames(df, row_index(df), cids, list(channels), bin_freq)


def _flow_frames(df, idx, cids, channels, bin_freq):
    flows = {}
    for cid in dict.fromkeys(str(c) for c in cids):
        if cid not in idx:
            continue
        a, b = idx[cid]
        gg = df.iloc[a:b]          # already sorted by datetime within the flow
        gg = gg.drop_duplicates("datetime", keep="first").set_index("datetime")
        # time step taken from the DATA (smallest gap between rows), not from a config value that may
        # not match the file: a wrong grid would drop real points or insert fake zeros
        dif = np.diff(gg.index.values).astype("timedelta64[s]").astype(np.int64)
        dif = dif[dif > 0]
        step = pd.Timedelta(seconds=int(dif.min())) if dif.size else pd.Timedelta(bin_freq)
        full = pd.date_range(gg.index.min(), gg.index.max(), freq=step)
        for ch in channels:
            if ch == "mean_iat" and ch not in gg.columns and "total_mean_iat" in gg.columns:
                gg["mean_iat"] = gg["total_mean_iat"]
            if ch == "mean_packet_size" and ch not in gg.columns and "total_mean_packet_size" in gg.columns:
                gg["mean_packet_size"] = gg["total_mean_packet_size"]
        cols = {ch: (pd.to_numeric(gg[ch], errors="coerce") if ch in gg.columns else pd.Series(0.0, index=gg.index))
                for ch in channels}
        frame = pd.DataFrame(cols).reindex(full).fillna(0.0)
        flows[str(cid)] = {"cid": str(cid), "frame": frame[channels].to_numpy(dtype=np.float32), "index": full,
                           "protocol": gg["protocol"].iloc[0] if "protocol" in gg.columns else "N/A",
                           "src_port": gg["src_port"].iloc[0] if "src_port" in gg.columns else "N/A",
                           "dst_port": gg["dst_port"].iloc[0] if "dst_port" in gg.columns else "N/A"}
    return flows


# ----------------------------------------------------------------------------
# KL per device maker (OUI) runs
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def split_load_scores(run_folder):
    """Original anomaly_kl split layout: concat every split*/scores_all.csv with a 'split' column."""
    dfs = []
    for sf in sorted(glob.glob(os.path.join(run_folder, "split*"))):
        f = os.path.join(sf, "scores_all.csv")
        if os.path.exists(f):
            d = fast_read_csv(f)
            d["split"] = os.path.basename(sf)
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# ==================================================================================================
# Saved analyses ("runs"): listing, readable names, and the run picker in the sidebar
# ==================================================================================================
def list_runs(runs_dir, skip=("_filter_cache",)):
    """Saved runs of a method, NEWEST FIRST (by folder time), so a run the pipeline just made comes first."""
    if not os.path.isdir(runs_dir):
        return []
    runs = [d for d in os.listdir(runs_dir)
            if os.path.isdir(os.path.join(runs_dir, d)) and d not in skip and not d.startswith(".")]

    def _t(d):
        try:
            return os.path.getmtime(os.path.join(runs_dir, d))
        except OSError:
            return 0.0
    return sorted(runs, key=lambda d: (_t(d), d), reverse=True)


def _granularity(*texts):
    """'1min' / '60s' / 'new_data_aggregated_5min' / 'gap10_…' -> '1-minute' / '5-minute' / '10-second'."""
    for t in texts:
        m = re.search(r"(?<![0-9])(\d+)\s*(min|m|s|sec)(?![a-z])", str(t).lower())
        if not m:
            continue
        n, u = int(m.group(1)), m.group(2)
        secs = n * 60 if u in ("min", "m") else n
        return f"{secs // 60}-minute" if secs % 60 == 0 else f"{secs}-second"
    return ""


@st.cache_data(show_spinner=False)
def run_props(run_dir):
    """(granularity, minimum flow duration in minutes, cfg, summary text) of a saved run, from its
    run_config.json / summary.txt: e.g. ('5-minute', 10.0, …) for a 5-min run with --min-bins 2."""
    name = os.path.basename(run_dir.rstrip("/"))
    cfg = read_config(run_dir)
    summ = ""
    try:
        with open(os.path.join(run_dir, "summary.txt"), errors="replace") as fh:
            summ = fh.read(4000)
    except OSError:
        pass
    m_feat = re.search(r"^features:\s*(\S+)", summ, re.M)
    feat = os.path.basename(str(cfg.get("features_file") or cfg.get("csv") or (m_feat.group(1) if m_feat else "")))
    # the DATA file's granularity first (it is the truth), then the run's --bin, then the run name
    gran = _granularity(feat, cfg.get("bin", ""), name)
    # minimum flow duration: --min-minutes, else --min-bins (cfg or the '_b<N>_' in the name) x bin
    gmin = (int(gran.split("-")[0]) / (1 if gran.endswith("minute") else 60)) if gran else None
    mins = 0.0
    try:
        mins = float(cfg.get("min_minutes") or 0)
    except (TypeError, ValueError):
        pass
    if not mins and gmin:
        mb = cfg.get("min_bins")
        if mb is None:
            mm = re.search(r"_b(\d+)_", name)
            mb = mm.group(1) if mm else None
        try:
            mins = float(mb) * gmin if mb is not None else 0.0
        except (TypeError, ValueError):
            mins = 0.0
    return gran, mins, cfg, summ


@st.cache_data(show_spinner=False)
def run_label(run_dir):
    """Readable name of a saved run, from what the run itself records:
    '1-minute data · flows ≥ 1 h · 5,396 flows · run 2 · 20 Nov 2026'. RUN_LABELS overrides it."""
    name = os.path.basename(run_dir.rstrip("/"))
    if name in RUN_LABELS:
        return RUN_LABELS[name]
    gran, mins, cfg, summ = run_props(run_dir)
    parts = [f"{gran} data"] if gran else []
    if mins:
        parts.append("flows ≥ " + (f"{mins / 60:g} h" if mins >= 60 else f"{mins:g} min"))
    if cfg.get("length_groups"):
        parts.append("by flow length")
    if cfg.get("split_type") == "random":
        parts.append(f"{cfg.get('n_splits') or 5} splits")
    if cfg.get("exclude_ports"):
        parts.append("without port " + ", ".join(str(p) for p in cfg["exclude_ports"]))
    n_fl = cfg.get("n_flows")
    if not n_fl and cfg.get("n_A") is not None and cfg.get("n_B") is not None:
        n_fl = int(cfg["n_A"]) + int(cfg["n_B"])
    if not n_fl:
        mk = re.search(r"kept flows:\s*(\d+)", summ)
        n_fl = int(mk.group(1)) if mk else None
    if n_fl:
        parts.append(f"{int(n_fl):,} flows")
    elif glob.glob(os.path.join(run_dir, "split*", "scores_all.csv")):     # KL-OUI runs have no run_config
        try:
            d = split_load_scores(run_dir)
            parts.append(f"{len(d):,} flows · {d['split'].nunique()} splits")
        except Exception:
            pass
    m = re.search(r"run(\d+)$", name)
    if m:
        parts.append(f"run {m.group(1)}")
    try:
        parts.append(pd.Timestamp(os.path.getmtime(run_dir), unit="s").strftime("%d %b %Y"))
    except Exception:
        pass
    return " · ".join(parts) or name


def run_rule_default(run_dir, page_key):
    """Default flow for this run from RUN_DEFAULTS (or None)."""
    rules = RUN_DEFAULTS.get(page_key) or []
    if not rules:
        return None
    gran, mins, _, _ = run_props(run_dir)
    for g, m, flow in rules:
        if gran == g and mins and abs(mins - m) < 1e-6:
            return flow
    return None


def _run_has_flow(run_dir, page_key, prefix):
    """Does this run list the page's default flow among its possible anomalies?"""
    try:
        if page_key == "kloui":
            d = split_load_scores(run_dir)
            if d.empty or "cid" not in d.columns:
                return False
            ids = d.loc[map_unique(d["sig_anomaly"], as_bool)
                        .astype(bool), "cid"]
        else:
            d = read_csv_cached(os.path.join(run_dir, "anomalous_flows.csv"))
            col = next((c for c in ("conn_id", "cid") if c in d.columns), None)
            if col is None:
                return False
            ids = d[col]
        return bool(ids.astype(str).str.startswith(prefix).any())
    except Exception:
        return False


def pick_run(runs_dir, page_key):
    """The saved analysis a page shows. One run -> used silently; several -> a 'Saved analysis' dropdown
    with readable names (no paths). Returns the run folder, or None."""
    runs = list_runs(runs_dir)
    if not runs:
        return None
    if len(runs) == 1:
        return os.path.join(runs_dir, runs[0])
    d = DEFAULT_RUN.get(page_key)
    if d not in runs and RUN_DEFAULTS.get(page_key):
        # open on the run matching the page's FIRST rule (newest such run if several)
        d = next((r for r in runs if run_rule_default(os.path.join(runs_dir, r), page_key) ==
                  RUN_DEFAULTS[page_key][0][2]), None)
    if d not in runs and DEFAULT_PICK.get(page_key):
        d = next((r for r in runs if _run_has_flow(os.path.join(runs_dir, r), page_key, DEFAULT_PICK[page_key])),
                 None)
    labels = {r: run_label(os.path.join(runs_dir, r)) for r in runs}
    dup = {v for v in labels.values() if list(labels.values()).count(v) > 1}
    labels = {r: (f"{v} · {r[:24]}" if v in dup else v) for r, v in labels.items()}   # keep names distinct
    st.sidebar.header("Analysis")
    name = st.sidebar.selectbox(
        "Saved analysis", runs, index=runs.index(d) if d in runs else 0,
        format_func=lambda r: labels[r], key=f"run_{page_key}",
        help="Which saved run of this method the page shows (runs differ in data granularity or settings).")
    return os.path.join(runs_dir, name)


# ==================================================================================================
# OUI -> vendor (device maker) name (see the module docstring)
# ==================================================================================================
try:
    from netaddr import OUI as _NetaddrOUI
    HAVE_NETADDR = True
except Exception:          # netaddr not installed -> overrides CSV + randomized detection only
    _NetaddrOUI = None
    HAVE_NETADDR = False
_VENDOR_SUFFIXES = re.compile(
    r"[,.]?\s+(inc|inc\.|incorporated|corp|corp\.|corporation|co\.?,? ?ltd\.?|co\.|ltd\.?|limited|llc|"
    r"gmbh|s\.?a\.?|s\.?p\.?a\.?|b\.?v\.?|ag|plc|technology|technologies|electronics|international)\.?$",
    re.IGNORECASE)


def _norm_oui(o):
    """'B8:27:EB', 'b8-27-eb', 'b827eb', 'b8:27:eb:12:34:56' -> 'B827EB' (first 3 bytes), else ''."""
    s = re.sub(r"[^0-9A-Fa-f]", "", str(o or ""))
    return s[:6].upper() if len(s) >= 6 else ""


@st.cache_data(show_spinner=False)
def _vendor_overrides(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        d = pd.read_csv(path, dtype=str)
        oc = next((c for c in d.columns if c.lower() in ("oui", "prefix", "mac_prefix", "assignment")), d.columns[0])
        vc = next((c for c in d.columns if c.lower() in ("vendor", "name", "organization", "org",
                                                          "organization name", "manufacturer")), d.columns[-1])
        return {_norm_oui(o): str(v).strip() for o, v in zip(d[oc], d[vc]) if _norm_oui(o) and str(v).strip()}
    except Exception:
        return {}


def _short_vendor(name, maxlen=28):
    """Trim legal suffixes so labels stay short: 'Raspberry Pi Foundation' stays, 'Google, Inc.' -> 'Google'."""
    n = str(name).strip()
    for _ in range(3):
        n2 = _VENDOR_SUFFIXES.sub("", n).strip(" ,.")
        if n2 == n:
            break
        n = n2
    return n if len(n) <= maxlen else n[:maxlen - 1] + "…"


@functools.lru_cache(maxsize=200_000)
def oui_vendor(oui, short=True):
    """Vendor (manufacturer) name for an OUI / MAC prefix. Never raises."""
    key = _norm_oui(oui)
    if not key:
        return ""
    ov = _vendor_overrides(OUI_VENDOR_CSV)
    if key in ov:
        return ov[key]
    if int(key[:2], 16) & 0b10:          # locally-administered bit -> randomized / private MAC
        return "randomized MAC"
    if HAVE_NETADDR:
        try:
            org = _NetaddrOUI(key).registration().org
            return _short_vendor(org) if short else str(org)
        except Exception:
            pass
    return "unknown vendor"


def oui_label(oui):
    """'b8:27:eb · Raspberry Pi Foundation' (or just the OUI if no vendor can be derived)."""
    v = oui_vendor(oui)
    return f"{oui} · {v}" if v else str(oui)


def oui_in_name(name):
    """The OUI token of a series name like '22101113e3ce_b8:27:eb_in' (oui-router forecast series), else ''.
    Only a token of exactly 3 bytes counts, so router ids / flow ids never match."""
    for tok in str(name).split("_"):
        if len(re.sub(r"[^0-9A-Fa-f]", "", tok)) == 6 and re.fullmatch(r"[0-9A-Fa-f:.\-]+", tok):
            return tok
    return ""


def add_vendor_col(df, oui_col="oui", name="vendor"):
    """Insert a vendor column right after the OUI column (no-op if there is no OUI column)."""
    if df is None or oui_col not in getattr(df, "columns", []):
        return df
    df = df.copy()
    if name in df.columns:
        df = df.drop(columns=[name])
    df.insert(list(df.columns).index(oui_col) + 1, name, map_unique(df[oui_col], oui_vendor))
    return df
