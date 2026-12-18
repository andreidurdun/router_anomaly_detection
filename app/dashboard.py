#!/usr/bin/env python3
"""
oui_router_dashboard.py  —  multi-experiment anomaly dashboard

One Streamlit app, several experiment pages (picked in the sidebar), each reading
its own results folder under <project>/results/.  dashboard.py is NOT touched.

Pages (sidebar: "What do you want to look at?" -> method)
  ① Connections (flows) — three identical pages (shared layout):
      • KL — distribution distance     : anomaly_kl.py      results/anomaly_kl/<run>/scores.csv, anomalous_flows.csv,
                                                             nearest_reference.csv, run_config.json
      • KDE — density                  : kde_anomaly.py     results/kde/<run>/scores.csv, anomalous_flows.csv,
                                                             nearest_normal.csv, run_config.json
      • KL per device maker (OUI)      : anomaly_kl_oui     results/anomaly_kl_oui/<run>/split*/scores_all.csv (+ summary.txt)
  ② Device-maker traffic (windows)     : oui_router_anomaly.py  results/oui_router/<tag>/window_scores.csv,
                                         series_summary.csv + oui_windows parquet (per-window KDE & KL)
  ③ Forecasting (sliding-window)       : forecast_sliding_anomaly.py  results/sliding/<rep>/<conn>/<target>/...

OUI -> vendor names: IEEE registry bundled with `netaddr` (offline) + optional overrides CSV
($OUI_VENDOR_CSV, default <project>/data/oui_vendors.csv, columns: oui,vendor).

Device detection (results/device_detection, check_random_oui.py) is NOT included.

The experiment selector is a sidebar radio rather than st.tabs so that only the
active page loads its data (the flow parquet is large).

RUN
    streamlit run oui_router_dashboard.py
"""
import glob
import json
import functools
import math
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

# WebGL scatter: renders the FULL series (no downsampling) far faster in the browser than SVG.
# Used for the forecast plots (few subplots each, well under the browser's WebGL-context limit).
GL = go.Scattergl

# st.fragment: a decorated block re-runs ONLY itself when its own widgets change, instead of re-running
# the whole page. Big win for sliders/toggles. Fall back to a no-op decorator on older Streamlit.
_FRAGMENT = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)


def fragment(fn):
    return _FRAGMENT(fn) if _FRAGMENT else fn

st.set_page_config(layout="wide")
# let wide charts (the many-column grids rendered with show_scroll(fig, fit=False)) scroll sideways
# instead of being squeezed into the page width.
st.markdown(
    "<style>"
    "div[data-testid='stPlotlyChart']{overflow-x:auto;overflow-y:hidden;}"
    # keep the Plotly zoom/pan toolbar always visible (some Streamlit versions fade it until hover)
    ".modebar,.modebar-container{opacity:1 !important;}"
    "</style>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Project paths (fixed on the server; never shown or editable in the app — override with $ANOMALY_ROOT)
# ----------------------------------------------------------------------------
PROJECT_ROOT = os.environ.get("ANOMALY_ROOT", "/mnt/anomaly_detection")  # override on deploy, no code edit
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "parquet")   # holds the parquet files below
DEF_OUI_RUNS = os.path.join(PROJECT_ROOT, "results", "oui_router")
DEF_WINDOWS_PARQUET = os.path.join(DATA_DIR, "oui_windows.parquet")     # OUI window signal
DEF_SERIES_PARQUET = os.path.join(DATA_DIR, "oui_series.parquet")       # (pre-window OUI series)
DEF_KL_RUNS = os.path.join(PROJECT_ROOT, "results", "anomaly_kl")
DEF_SPLIT_RUNS = os.path.join(PROJECT_ROOT, "results", "anomaly_kl_oui")   # split KL-OUI runs (each run has split*/scores_all.csv)
DEF_KDE_RUNS = os.path.join(PROJECT_ROOT, "results", "kde")
DEF_OA_RUNS = os.path.join(PROJECT_ROOT, "results", "oui_anomaly")
DEF_SLIDING_RUNS = os.path.join(PROJECT_ROOT, "results", "sliding")   # forecast_sliding_anomaly.py
DEF_FLOW_PARQUET = os.path.join(DATA_DIR, "new_data_aggregated_60s.parquet")
# the per-flow signal lives in a parquet whose BIN must match the run that produced the scores
FLOW_PARQUET_BY_BIN = {
    "1min": "new_data_aggregated_60s.parquet", "60s": "new_data_aggregated_60s.parquet",
    "1m": "new_data_aggregated_60s.parquet", "1t": "new_data_aggregated_60s.parquet",
    "5min": "new_data_aggregated_5min.parquet", "300s": "new_data_aggregated_5min.parquet",
    "5m": "new_data_aggregated_5min.parquet", "5t": "new_data_aggregated_5min.parquet",
}

DEFAULT_WIN_CHANNELS = ["packet_count", "bytes", "n_conns"]

# ----------------------------------------------------------------------------
# Theme handling (light / dark)
# ----------------------------------------------------------------------------
THEMES = {
    "light": dict(
        bg="#ffffff", fg="#111111", grid="#eeeeee", vline="#555555",
        bar_bg="#f2f2f2", bar_fg="#111111", hint="#444444",
        kde="#d62728", kl="#ff7f0e", both="#d6117f", normal="#1f77b4", muted="#cccccc",
        shade_kde="rgba(214,39,40,0.14)", shade_kl="rgba(255,127,14,0.16)",
        shade_both="rgba(214,17,127,0.18)", shade_anom="rgba(214,39,40,0.14)",
    ),
    "dark": dict(
        bg="#171614", fg="#e6e6e6", grid="#2f313b", vline="#999999",
        bar_bg="#1e1e1e", bar_fg="#dddddd", hint="#aaaaaa",
        kde="#ff5a5f", kl="#ffa23a", both="#ff3fd0", normal="#4aa3ff", muted="#9aa0a6",
        shade_kde="rgba(255,90,95,0.16)", shade_kl="rgba(255,162,58,0.18)",
        shade_both="rgba(255,63,208,0.24)", shade_anom="rgba(255,90,95,0.16)",
    ),
}
REGION_PALETTE = ["#4aa3ff", "#ffa23a", "#2ca02c", "#d6117f", "#9467bd",
                  "#17becf", "#e377c2", "#bcbd22", "#8c564b", "#ff5a5f",
                  "#1f77b4", "#7f7f7f", "#aec7e8", "#98df8a", "#c5b0d5"]


def detect_theme():
    try:
        t = st.context.theme.type
        if t in ("light", "dark"):
            return t
    except Exception:
        pass
    return None


detected = detect_theme()
theme_options = ["Dark", "Light"] + (["Auto"] if detected else [])
plot_theme = st.sidebar.radio("Plot theme", theme_options, horizontal=True, index=0)
theme_name = detected if plot_theme == "Auto" else plot_theme.lower()
TH = THEMES[theme_name]
FONT = dict(color=TH["fg"], size=10)
# A clearly-visible fill for the forecast prediction interval (the old shade was too faint to see).
PI_FILL = "rgba(255,162,58,0.22)" if theme_name == "dark" else "rgba(255,127,14,0.16)"
PI_EDGE = "rgba(255,162,58,0.55)" if theme_name == "dark" else "rgba(255,127,14,0.5)"
# KDE ∩ KL window highlight on the full-resolution plot — vivid red band + a solid red frame (chenar)
HILITE_LINE = "#ff2b2b"                 # the window's own line, in strong red
HILITE_FILL = "rgba(255,43,43,0.16)"    # red shaded band behind it
HILITE_EDGE = "#ff2b2b"                 # red outline framing the band
# forecast windows: context (past bins the model sees) vs horizon (bins it predicts) — neutral, never red
CTX_FILL = "rgba(150,160,175,0.14)" if theme_name == "dark" else "rgba(120,130,145,0.12)"
CTX_LEG = "rgba(150,160,175,0.55)"
HZ_FILL = "rgba(255,162,58,0.16)" if theme_name == "dark" else "rgba(255,127,14,0.12)"
HZ_LEG = "rgba(255,162,58,0.7)"
HZ_EDGE = "rgba(255,162,58,0.9)" if theme_name == "dark" else "rgba(255,127,14,0.9)"
# Zoom/pan toolbar styling — the default icons are near-invisible on a dark background, so colour
# them for contrast and keep the bar always shown (see show_scroll / show + the CSS below).
MODEBAR = dict(orientation="h", bgcolor="rgba(0,0,0,0)",
               color=TH["fg"], activecolor=TH["kl"])
PLOT_CFG = {"displaylogo": False, "displayModeBar": True}
BUILD_TAG = "2026-12-17a"   # bump each delivery so you can confirm the running app is the new code
# What each page shows when it opens (conn_id prefix; falls back to the first item if not in the run).
DEFAULT_PICK = {
    "kl": "d62e8cdf9a60_61923_179103731",
    "kde": "cc8f82e759c1_243_17916855726",
    "kloui": "66a6571d7f32_77479_179121413",
}
DEFAULT_FORECAST_SERIES = ("d62e8cdf9a60_147062_1791180733422", "packet_count")   # (connection, target)
DEFAULT_N_NORMALS = 10
# Saved analyses ("runs") are picked by NAME only — no server paths are shown or editable in the app.
# Every run gets a readable name AUTOMATICALLY (data granularity · flows · run number · date, see run_label);
# RUN_LABELS only overrides it. Each page opens on DEFAULT_RUN if set, else on the run that contains the
# page's DEFAULT_PICK flow, else on the newest run.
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


# ----------------------------------------------------------------------------
# Shared: zoomable scroll frame + plotly helper
# ----------------------------------------------------------------------------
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


def _fmt_dur(td):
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


def _toggle(label, value=False, help=None, key=None):
    """Sidebar on/off switch: st.sidebar.toggle when available, else a checkbox (older Streamlit)."""
    fn = getattr(st.sidebar, "toggle", None) or st.sidebar.checkbox
    try:
        return fn(label, value=value, help=help, key=key)
    except TypeError:
        return fn(label, value=value, key=key)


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


# ----------------------------------------------------------------------------
# OUI -> vendor name
#   1. overrides CSV (columns: oui, vendor) — for local names / corrections; path in $OUI_VENDOR_CSV,
#      default <project>/data/oui_vendors.csv (optional)
#   2. the IEEE registry bundled with the `netaddr` package (offline, no network needed)
#   3. locally-administered MACs -> "randomized MAC"; anything else -> "unknown vendor"
# ----------------------------------------------------------------------------
OUI_VENDOR_CSV = os.environ.get("OUI_VENDOR_CSV") or os.path.join(PROJECT_ROOT, "data", "oui_vendors.csv")
try:
    from netaddr import OUI as _NetaddrOUI
    _HAVE_NETADDR = True
except Exception:          # netaddr not installed -> overrides CSV + randomized detection only
    _NetaddrOUI = None
    _HAVE_NETADDR = False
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
    if _HAVE_NETADDR:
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


def vendor_in_name(name):
    tok = oui_in_name(name)
    return oui_vendor(tok) if tok else ""


def add_vendor_col(df, oui_col="oui", name="vendor"):
    """Insert a vendor column right after the OUI column (no-op if there is no OUI column)."""
    if df is None or oui_col not in getattr(df, "columns", []):
        return df
    df = df.copy()
    if name in df.columns:
        df = df.drop(columns=[name])
    df.insert(list(df.columns).index(oui_col) + 1, name, map_unique(df[oui_col], oui_vendor))
    return df


def map_unique(series, fn):
    """series.map(fn) evaluated once per DISTINCT value (OUIs repeat a lot: 100k rows, a few hundred OUIs)."""
    u = pd.unique(series)
    return series.map(dict(zip(u, (fn(x) for x in u))))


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
            ids = d.loc[map_unique(d["sig_anomaly"], lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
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


NO_RUN_MSG = "No saved analysis is available for this page yet."


# ----------------------------------------------------------------------------
# Shared embedding-experiment helpers (anomaly_kl, kde, oui_anomaly)
# ----------------------------------------------------------------------------
def flag_mask(sc):
    """A boolean 'flagged as anomaly' mask, whatever the method's column is."""
    for col in ("anomaly", "survivor", "sig_anomaly"):
        if col in sc.columns:
            s = sc[col]
            if s.dtype == object:
                return s.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).astype(bool)
            return s.astype(bool)
    return pd.Series(False, index=sc.index)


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
# Shared flow helpers (per-flow channel plots for KL / KDE)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def flow_meta_map(path):
    """conn_id -> protocol/src_port/dst_port/oui (one row per conn_id). Reads only those columns, so it is
    cheap even on the big flow parquet; used to annotate flows and the forecast series (device maker)."""
    want = ["conn_id", "protocol", "src_port", "dst_port", "oui"]
    try:
        import pyarrow.parquet as pq
        cols = [c for c in want if c in set(pq.ParquetFile(path).schema.names)]
    except Exception:
        return pd.DataFrame()
    if "conn_id" not in cols:
        return pd.DataFrame()
    d = pd.read_parquet(path, columns=cols)
    return d.drop_duplicates("conn_id").astype({"conn_id": str}).set_index("conn_id")


@st.cache_resource(show_spinner=False)
def load_flow_parquet(path):
    # cache_resource = ONE shared object: st.cache_data would hand back a deserialized COPY of the whole
    # (~300 MB) table on every call, i.e. on every rerun. Treat the result as read-only.
    # read ONLY the columns the flow plots use (drops bytes/router/oui/is_iot/conn_direction/has_ech):
    # less I/O + RAM, no change to anything shown. Falls back to all columns if the schema can't be read.
    want = ["conn_id", "datetime", "packet_count", "fwd_packet_count", "bwd_packet_count",
            "fwd_mean_packet_size", "bwd_mean_packet_size", "fwd_mean_iat", "bwd_mean_iat",
            "protocol", "src_port", "dst_port"]
    try:
        import pyarrow.parquet as pq
        have = set(pq.ParquetFile(path).schema.names)
        cols = [c for c in want if c in have]
    except Exception:
        cols = None
    df = pd.read_parquet(path, columns=cols) if cols else pd.read_parquet(path)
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
    # downcast floats to shrink RAM + speed ops (displayed values unchanged). conn_id is left as-is
    # (object) because it is used in groupby/merge and category dtype changes that behavior.
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    # sorted by flow, so each flow is one contiguous block of rows (see flow_row_index)
    df["conn_id"] = df["conn_id"].astype(str)
    return df.sort_values(["conn_id", "datetime"], kind="stable").reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def flow_row_index(path):
    """conn_id -> (first_row, end_row) in load_flow_parquet(path): a flow is a slice, not a 10M-row scan."""
    ids = load_flow_parquet(path)["conn_id"].to_numpy()
    if not len(ids):
        return {}
    cut = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(ids)]
    return dict(zip(ids[starts].tolist(), zip(starts.tolist(), ends.tolist())))


@st.cache_data(show_spinner=False)
def get_flow_frames(parquet_path, cids, channels, bin_freq="1min"):
    """Cached: build per-flow frames for the given conn_ids. Keyed on path + cids + channels + bin
    (all cheap to hash), so it is NOT recomputed on every rerun the way passing the 295 MB DataFrame
    would force. This was the main reason the flow pages reloaded slowly."""
    df, idx = load_flow_parquet(parquet_path), flow_row_index(parquet_path)
    return _flow_frames(df, idx, list(cids), list(channels), bin_freq)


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


def plot_flow_detail(t, flow, channels, color, holdout=0, ncols=3):
    C = len(channels)
    nrows = math.ceil(C / ncols)
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=channels, vertical_spacing=0.12, horizontal_spacing=0.05)
    x = flow["index"]
    h = len(x) - holdout
    for ci, ch in enumerate(channels):
        r, c = ci // ncols + 1, ci % ncols + 1
        fig.add_trace(go.Scatter(x=x, y=flow["frame"][:, ci], mode="lines+markers",
                                 line=dict(color=color, width=1.5), marker=dict(size=3),
                                 hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.5g}<extra></extra>", showlegend=False), row=r, col=c)
        if holdout and h > 0:
            fig.add_vline(x=x[h], line_width=1.5, line_dash="dot", line_color=TH["vline"], row=r, col=c)
    fig.update_xaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickformat="%m-%d %H:%M",
                     nticks=5, tickfont=dict(size=8, color=TH["fg"]))
    fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=8, color=TH["fg"]))
    fig.update_annotations(font=dict(color=TH["fg"]))
    dur = _fmt_dur(flow["index"][-1] - flow["index"][0]) if len(flow["index"]) else "?"
    fig.update_layout(height=260 * nrows + 60, margin=dict(l=40, r=20, t=50, b=30),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                      title=dict(text=f"{t['tag']} | {flow['protocol']} {flow['src_port']}→{flow['dst_port']} "
                                      f"| ⏱ {dur} | score={t['d']:.3g}", font=dict(size=13, color=TH["fg"])))
    return sync_x(fig)          # zoom one channel -> every channel of this flow follows


# ============================================================================
# PAGE 1 — OUI × Router (windows)   [oui_router_anomaly.py]
# ============================================================================
@st.cache_data(show_spinner=False)
def win_list_channels(windows_path):
    try:
        import pyarrow.parquet as pq
        names = set(pq.ParquetFile(windows_path).schema_arrow.names)
    except Exception:
        return DEFAULT_WIN_CHANNELS
    return [c for c in DEFAULT_WIN_CHANNELS if c in names] or \
           [c for c in names if c not in
            ("window_id", "series_id", "router", "oui", "direction", "start", "end", "n_active_bins")]


@st.cache_data(show_spinner=False)
def win_load_scores(run_folder):
    f = os.path.join(run_folder, "window_scores.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    df = pd.read_csv(f)
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    for c in ("kde_anom", "kl_anom"):
        if c in df.columns:
            df[c] = df[c].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).astype(bool)
    for c in ("kde_score", "kl_D", "kde_rank_in_series", "kl_rank_in_series", "kl_sig_anom"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def win_load_summary(run_folder):
    f = os.path.join(run_folder, "series_summary.csv")
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()


@st.cache_resource(show_spinner=False)
def win_load_frames(windows_path, run_folder, channels):
    # shared read-only object (st.cache_data would deserialize every window of the run on each rerun)
    scores = win_load_scores(run_folder)
    if scores.empty or not os.path.exists(windows_path):
        return {}
    wanted = set(scores["window_id"].astype(str))
    cols = ["window_id", "series_id", "start", "end"] + channels
    try:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(windows_path).schema_arrow.names)
        cols = [c for c in cols if c in avail]
    except Exception:
        pass
    wdf = pd.read_parquet(windows_path, columns=cols)
    wdf = wdf[wdf["window_id"].astype(str).isin(wanted)].copy()
    wdf["start"] = pd.to_datetime(wdf["start"], errors="coerce")
    if "end" in wdf.columns:
        wdf["end"] = pd.to_datetime(wdf["end"], errors="coerce")
    out = {}
    for sid, g in wdf.groupby("series_id", sort=False):
        g = g.sort_values("start").reset_index(drop=True)
        rec = {"window_id": g["window_id"].astype(str).to_numpy(), "start": g["start"].to_numpy()}
        for ch in channels:
            if ch in g.columns:
                rec[ch] = [np.asarray(v, dtype=np.float32) for v in g[ch]]
        step_s = None
        if "end" in g.columns and channels and channels[0] in rec and len(g):
            wl = len(rec[channels[0]][0])
            if wl > 1 and pd.notna(g["end"].iloc[0]) and pd.notna(g["start"].iloc[0]):
                span = (g["end"].iloc[0] - g["start"].iloc[0]) / np.timedelta64(1, "s")
                step_s = float(span) / (wl - 1) if span > 0 else None
        rec["step_s"] = step_s
        out[sid] = rec
    return out


# windows page: which detector's anomalies to draw.  Colour = WHO flagged the window (always the same):
#   red = KDE ∩ KL (both) · violet = KDE only · orange = KL only.  The selector only filters WHICH windows show.
WIN_STYLE = {   # line, band fill, frame
    "both": (HILITE_LINE, HILITE_FILL, HILITE_EDGE),
    "kde": ("#a970ff", "rgba(169,112,255,0.16)", "#a970ff"),
    "kl": ("#ff9f1c", "rgba(255,159,28,0.16)", "#ff9f1c"),
}
WIN_NAME = {"both": "KDE ∩ KL (both)", "kde": "KDE only", "kl": "KL only"}      # who flagged ONE window
# legend of the full-resolution plot: each detector's entry shows ALL its windows (incl. the ones the
# other detector also flagged), so turning KDE or KL on never hides the intersection
WIN_LEGEND = {"both": "KDE ∩ KL (both)", "kde": "KDE (all its windows)", "kl": "KL (all its windows)"}


def win_flags(frame):
    """(kde, kl) boolean arrays for a window-scores frame (missing column -> all False)."""
    n = len(frame)
    kde = frame["kde_anom"].to_numpy(dtype=bool) if "kde_anom" in frame.columns else np.zeros(n, bool)
    kl = frame["kl_anom"].to_numpy(dtype=bool) if "kl_anom" in frame.columns else np.zeros(n, bool)
    return kde, kl


def win_shown_mask(kde, kl, sel):
    """Windows to draw for the selected detectors: 'both' -> KDE∩KL, 'kde' -> every KDE window,
    'kl' -> every KL window (each detector's anomalies independently of the other)."""
    kde, kl = np.asarray(kde, bool), np.asarray(kl, bool)
    m = np.zeros(kde.shape, bool)
    if "both" in sel:
        m |= kde & kl
    if "kde" in sel:
        m |= kde
    if "kl" in sel:
        m |= kl
    return m


def win_cat(kde_j, kl_j):
    return "both" if (kde_j and kl_j) else ("kde" if kde_j else ("kl" if kl_j else ""))


def win_series_label(row):
    return (f"{oui_label(row['oui'])} | {row['router']} | {row['direction']}  "
            f"[{row.get('n_windows', '?')}w · KDE {int(row.get('n_kde_anom', 0))} · "
            f"KL {int(row.get('n_kl_anom', 0))} · ∩ {int(row.get('n_both_anom', 0))}]")


def win_plot_fullres(rec, ss, channels, col_w=1400, row_h=200):
    """Every window end to end. ALL three kinds of flagged windows are in the figure, each kind as ONE legend
    entry (framed band + coloured line, toggled together): 'KDE ∩ KL (both)' is ON by default, 'KDE' and 'KL'
    (ALL windows of that detector, the shared ones too) start OFF — click them in the legend to show them.
    Red is drawn last, so a window flagged by both stays red whatever else is switched on."""
    C = len(channels)
    step_s = rec.get("step_s") or 1.0
    starts = pd.to_datetime(rec["start"])
    sidx = ss.set_index(ss["window_id"].astype(str))
    wids = rec["window_id"]
    kde = np.array([bool(sidx["kde_anom"].get(w, False)) if "kde_anom" in sidx else False for w in wids])
    kl = np.array([bool(sidx["kl_anom"].get(w, False)) if "kl_anom" in sidx else False for w in wids])
    member = {"kde": kde, "kl": kl, "both": kde & kl}     # KDE / KL = every window that detector flagged
    fig = make_subplots(rows=C, cols=1, shared_xaxes=True, subplot_titles=channels, vertical_spacing=0.07)
    in_legend = set()

    for ci, ch in enumerate(channels):
        if ch not in rec:
            continue
        tts = [(starts[j] + pd.to_timedelta(np.arange(a.size) * step_s, unit="s")).values
               for j, a in enumerate(rec[ch])]
        if not tts:
            continue
        allv = np.concatenate([a for a in rec[ch] if a.size]) if any(a.size for a in rec[ch]) else np.zeros(1)
        lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
        pad = (hi - lo) * 0.06 or 1.0
        lo, hi = lo - pad, hi + pad            # bands span the full (fixed) y-range of this subplot
        # 1) framed bands: one trace per kind (all its windows, separated by None) -> legend toggles them
        for cat in ("kde", "kl", "both"):
            js = [j for j in range(len(wids)) if member[cat][j] and rec[ch][j].size]
            if not js:
                continue
            bx, by = [], []
            for j in js:
                t0, t1 = tts[j][0], tts[j][-1]
                bx += [t0, t1, t1, t0, t0, None]
                by += [lo, lo, hi, hi, lo, None]
            _, fc, ec = WIN_STYLE[cat]
            fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", fill="toself", fillcolor=fc,
                                     line=dict(color=ec, width=1.6), hoverinfo="skip",
                                     legendgroup=cat, showlegend=False,
                                     visible=True if cat == "both" else "legendonly"), row=ci + 1, col=1)
        # 2) the series itself (blue)
        win_idx = np.concatenate([np.full(a.size, jj, dtype=int) for jj, a in enumerate(rec[ch])])
        fig.add_trace(go.Scatter(x=np.concatenate(tts), y=np.concatenate(rec[ch]), mode="lines",
                                 line=dict(color=TH["normal"], width=0.9), customdata=win_idx,
                                 hovertemplate="win %{customdata} · %{x|%m-%d %H:%M}<br>%{y:.4g}<extra></extra>",
                                 showlegend=False), row=ci + 1, col=1)
        # 3) the flagged windows' own line, coloured by kind (same legend group as its band)
        for cat in ("kde", "kl", "both"):
            js = [j for j in range(len(wids)) if member[cat][j] and rec[ch][j].size]
            if not js:
                continue
            lx, ly, ld = [], [], []
            for j in js:
                lx += list(tts[j]) + [None]
                ly += list(rec[ch][j]) + [None]
                ld += [j] * rec[ch][j].size + [None]
            lc = WIN_STYLE[cat][0]
            fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=lc, width=2.2), customdata=ld,
                                     name=WIN_LEGEND[cat], legendgroup=cat, showlegend=cat not in in_legend,
                                     visible=True if cat == "both" else "legendonly",
                                     hovertemplate=f"{WIN_LEGEND[cat]} · win %{{customdata}}<br>"
                                                   f"%{{x|%m-%d %H:%M}}<br>%{{y:.4g}}<extra></extra>"),
                          row=ci + 1, col=1)
            in_legend.add(cat)
        fig.update_yaxes(range=[lo, hi], row=ci + 1, col=1)
    fig.update_xaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=8, color=TH["fg"]))
    fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=8, color=TH["fg"]), zeroline=False)
    fig.update_annotations(font=dict(size=11, color=TH["fg"]))
    fig.update_layout(height=row_h * C + 110, width=col_w, margin=dict(l=55, r=15, t=96, b=30),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.015, x=0, xanchor="left",
                                  font=dict(size=11), bgcolor="rgba(0,0,0,0)", traceorder="normal",
                                  groupclick="togglegroup"),
                      title=dict(text="Full-resolution series — framed bands = flagged windows "
                                      "(click KDE / KL in the legend to show all their windows)",
                                 x=0, xanchor="left", xref="paper",
                                 y=1, yanchor="top", yref="container",
                                 font=dict(size=13, color=TH["fg"])),
                      title_pad=dict(t=6, l=2))
    return fig


def win_plot_window(rec, idx, ss, channels, ncols=3):
    C = len(channels)
    nrows = math.ceil(C / ncols)
    wid = rec["window_id"][idx]
    sset = set(ss["window_id"].astype(str))
    srow = ss.set_index(ss["window_id"].astype(str)).loc[wid] if wid in sset else None
    step_s = rec.get("step_s") or 1.0
    t0 = pd.to_datetime(rec["start"][idx])
    cat = win_cat(bool(srow.get("kde_anom", False)), bool(srow.get("kl_anom", False))) if srow is not None else ""
    lc = WIN_STYLE[cat][0] if cat else TH["normal"]
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=channels, vertical_spacing=0.14, horizontal_spacing=0.06)
    for ci, ch in enumerate(channels):
        r, c = ci // ncols + 1, ci % ncols + 1
        arr = rec[ch][idx] if ch in rec else np.zeros(1)
        tt = t0 + pd.to_timedelta(np.arange(arr.size) * step_s, unit="s")
        fig.add_trace(go.Scatter(x=tt, y=arr, mode="lines+markers", line=dict(color=lc, width=1.4),
                                 marker=dict(size=3), hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.5g}<extra></extra>",
                                 showlegend=False), row=r, col=c)
    fig.update_xaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickformat="%H:%M", nticks=5, tickfont=dict(size=8, color=TH["fg"]))
    fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=8, color=TH["fg"]))
    fig.update_annotations(font=dict(color=TH["fg"]))
    sub = f"  [{WIN_NAME[cat]}]" if cat else "  [not flagged]"
    fig.update_layout(height=240 * nrows + 70, margin=dict(l=45, r=20, t=55, b=30),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                      title=dict(text=f"window {idx}  |  {pd.Timestamp(t0)}{sub}", font=dict(size=13, color=TH["fg"])))
    return sync_x(fig)          # zoom one channel -> every channel of this window follows


# ============================================================================
# Plain-language help shown at the top of each page (for first-time users)
# ============================================================================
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
            "- **fwd_… / bwd_…** — the same split by direction (forward = client→server, backward = server→client).\n\n"
            "Compare the **red** (possible-anomaly) flow against the **blue** normal flows next to it: a real "
            "anomaly looks different in shape or level from the normal ones.")


def page_oui_router():
    st.title("Device-maker traffic · windows (KDE · KL)")
    st.caption("Per-series (router × OUI × direction) window anomalies from oui_router_anomaly.py. Two independent "
               "detectors score every window: **KDE** (an isolated / atypical moment) and **KL** (a sustained "
               "change). All methods are included; on the plot only **KDE ∩ KL** is switched on by default — click "
               "**KDE** / **KL** in the plot legend to show all their windows too.")
    page_help("oui_router")
    color_legend("windows")
    windows_path = resolve_parquet(DATA_DIR, DEF_WINDOWS_PARQUET, patterns=["oui_*.parquet"])
    run = pick_run(DEF_OUI_RUNS, "windows")
    if run is None:
        st.warning(NO_RUN_MSG); return
    scores = win_load_scores(run)
    if scores.empty:
        st.warning("No window_scores.csv in this run."); return
    summary = win_load_summary(run)
    channels = win_list_channels(windows_path)
    if not os.path.exists(windows_path):
        st.warning("The traffic signal for this analysis isn't available, so only the scores can be shown.")

    kde_all, kl_all = win_flags(scores)
    c = st.columns(5)
    c[0].metric("Series", f"{scores['series_id'].nunique():,}")
    c[1].metric("Windows", f"{len(scores):,}")
    c[2].metric("KDE anomalies", f"{int(kde_all.sum()):,}")
    c[3].metric("KL anomalies", f"{int(kl_all.sum()):,}")
    c[4].metric("KDE ∩ KL", f"{int((kde_all & kl_all).sum()):,}")

    sel = {"both", "kde", "kl"}          # every method is included (the plot legend decides what is drawn)
    sc2 = scores.assign(_shown=win_shown_mask(kde_all, kl_all, sel), _kde=kde_all, _kl=kl_all,
                        _both=kde_all & kl_all)
    per = sc2.groupby("series_id").agg(n_kde_anom=("_kde", "sum"), n_kl_anom=("_kl", "sum"),
                                       n_both_anom=("_both", "sum"), n_shown=("_shown", "sum"))
    base = summary.copy() if not summary.empty else (
        scores.groupby("series_id").agg(router=("router", "first"), oui=("oui", "first"),
            direction=("direction", "first"), n_windows=("window_id", "size")).reset_index())
    for col in ("n_kde_anom", "n_kl_anom", "n_both_anom", "n_shown"):     # always from window_scores
        base[col] = base["series_id"].map(per[col]).fillna(0).astype(int)
    if "n_windows" in base.columns:
        base["n_windows"] = pd.to_numeric(base["n_windows"], errors="coerce").fillna(0).astype(int)

    # ---- router + series selection ON THE MAIN PAGE (not the sidebar) ----
    st.markdown("#### Select a series")
    fcols = st.columns([1.1, 1.6, 0.8, 1.2])
    base["_group"] = map_unique(base["oui"], oui_label)
    sel_router = fcols[0].selectbox("Router", ["All"] + sorted(base["router"].dropna().astype(str).unique()))
    sel_group = fcols[1].selectbox("Device maker (OUI · vendor)", ["All"] + sorted(base["_group"].dropna().unique()),
                                   help="Device maker = the OUI (first 3 bytes of the MAC) with its vendor name.")
    sel_dir = fcols[2].selectbox("Direction", ["All"] + sorted(base["direction"].dropna().astype(str).unique()))
    only_shown = fcols[3].checkbox("Only series with anomalies", value=True,
                                   help="Keep only series with at least one window flagged by KDE or KL.")
    fb = base.copy()
    if sel_router != "All":
        fb = fb[fb["router"].astype(str) == sel_router]
    if sel_group != "All":
        fb = fb[fb["_group"] == sel_group]
    if sel_dir != "All":
        fb = fb[fb["direction"].astype(str) == sel_dir]
    if only_shown and sel:
        fb = fb[fb["n_shown"] > 0]
    fb = fb.sort_values(["n_both_anom", "n_shown", "n_windows"], ascending=[False, False, False])
    if fb.empty:
        st.info("No series match these filters."); return
    labels = [win_series_label(r) for _, r in fb.iterrows()]
    sids = fb["series_id"].tolist()
    sel_sid = sids[labels.index(st.selectbox("Series", labels))]   # a series shows by default (first)

    st.sidebar.header("Display")
    show_channels = st.sidebar.multiselect("Channels", channels, default=channels)
    show_fullres = st.sidebar.checkbox("Full-resolution reconstruction", value=True)
    if not show_channels:
        st.warning("Select at least one channel."); return

    srow = fb[fb["series_id"] == sel_sid].iloc[0]
    st.subheader(f"{oui_label(srow['oui'])}  ·  {srow['router']}  ·  {srow['direction']}")
    m = st.columns(4)
    m[0].metric("Windows", int(srow.get("n_windows", 0)))
    m[1].metric("KDE anomalies", int(srow.get("n_kde_anom", 0)))
    m[2].metric("KL anomalies", int(srow.get("n_kl_anom", 0)))
    m[3].metric("KDE ∩ KL", int(srow.get("n_both_anom", 0)))

    ss = scores[scores["series_id"] == sel_sid].sort_values("start").reset_index(drop=True)

    frames = win_load_frames(windows_path, run, show_channels) if os.path.exists(windows_path) else {}
    rec = frames.get(sel_sid)
    if rec is None:
        st.info("No window signal for this series in the parquet, so there's nothing to plot. "
                "Pick another series.")
        return

    if show_fullres:
        st.markdown("#### Full-resolution reconstruction")
        st.caption("Every window end to end at bin resolution. **Framed bands = flagged windows**: red = KDE ∩ KL "
                   "(on by default, always on top), violet = all KDE windows, orange = all KL windows — click an "
                   "entry in the plot legend to show / hide it. Use the zoom bar above the plot to zoom into a time range.")
        ff = win_plot_fullres(rec, ss, show_channels)
        show_scroll(ff, prenorm=True)   # same zoom-bar slider as every other chart

    st.divider(); st.markdown("### 🔍 Inspect a window")
    sidx = ss.set_index(ss["window_id"].astype(str))
    rank = {"both": 0, "kde": 1, "kl": 2, "": 3}
    opts = []
    for i in range(len(rec["window_id"])):
        wid = rec["window_id"][i]
        k_, l_ = False, False
        if wid in sidx.index:
            rr = sidx.loc[wid]
            k_, l_ = bool(rr.get("kde_anom", False)), bool(rr.get("kl_anom", False))
        cat = win_cat(k_, l_)
        is_shown = bool(win_shown_mask([k_], [l_], sel)[0])
        tag = f"  [{WIN_NAME[cat]}]" if cat else ""
        opts.append((f"win {i}  {pd.Timestamp(rec['start'][i])}{tag}", i, (not is_shown, rank[cat], i)))
    opts.sort(key=lambda o: o[2])      # shown kinds first (both, KDE only, KL only), then the rest
    labels = [o[0] for o in opts]
    idx_of_label = {o[0]: o[1] for o in opts}

    if st.session_state.get("oui_win_sel") not in labels:
        st.session_state["oui_win_sel"] = labels[0] if labels else None
    if labels:
        sel_label = st.selectbox("Choose a window (flagged windows first: KDE ∩ KL, KDE only, KL only)", labels,
                                 key="oui_win_sel")
        idx = idx_of_label[sel_label]
        st.caption("All channels share one time axis — zoom any of them and the others follow.")
        show(win_plot_window(rec, idx, ss, show_channels))
    else:
        idx = None

    # ---- score distributions: one per detector, each coloured by ITS OWN flags ----
    st.divider(); st.markdown("### 📊 Score distribution of each method")
    scope = st.radio("Distribution over", ["this series", "all series in this run"], horizontal=True,
                     key="oui_dist_scope")
    pool = ss if scope == "this series" else scores
    p_kde, p_kl = win_flags(pool)
    sel_row = None
    if idx is not None:
        _wid = str(rec["window_id"][idx])
        _m = ss["window_id"].astype(str) == _wid
        sel_row = ss[_m].iloc[0] if _m.any() else None
    st.caption("Each method is shown with **its own** flags (independently of the other). Dashed line = the lowest "
               "score that method flagged; solid line = the window you are inspecting.")
    for col, lab, flg, cat, meth in (("kde_score", "KDE score (higher = more atypical moment)", p_kde, "kde", "KDE"),
                                     ("kl_D", "KL D (higher = bigger sustained change)", p_kl, "kl", "KL")):
        if col not in pool.columns or pool[col].notna().sum() == 0:
            continue
        vals = pd.to_numeric(pool[col], errors="coerce")
        thr = float(vals[flg].min()) if flg.any() and vals[flg].notna().any() else None
        sv = float(sel_row[col]) if sel_row is not None and pd.notna(sel_row.get(col)) else None
        render_score_distribution(vals, flg, lab, thr=thr, thr_label=f"lowest {meth}-flagged",
                                  sel=sv, sel_label=f"window {idx}" if idx is not None else "selected",
                                  title=f"{meth} — distribution of {col} ({scope})",
                                  flag_color=WIN_STYLE[cat][0], flag_name=f"{meth}-flagged")


# ============================================================================
# PAGE 2 & 3 — flow experiments (anomaly_kl / kde), shared renderer
# ============================================================================
@st.cache_resource(show_spinner=False)
def flow_load_scores(run_folder):
    # shared read-only frame: scores.csv can be large/wide, so no per-rerun copy (cache_data would copy)
    f = os.path.join(run_folder, "scores.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    df = fast_read_csv(f)
    for c in ("D_i", "neg_log_density", "gpd_pvalue", "region_id", "pc1", "pc2", "chronos_anom_score"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "cid" in df.columns:
        df["cid"] = df["cid"].astype(str)
    return df


@st.cache_resource(show_spinner=False)
def load_nearest_kde(run_folder):
    """KDE: anomaly cid -> ordered list of nearest NORMAL cids (from nearest_normal.csv)."""
    f = os.path.join(run_folder, "nearest_normal.csv")
    if not os.path.exists(f):
        return {}
    df = fast_read_csv(f)
    lists = df.get("nearest_normal_cids", pd.Series("", index=df.index)).fillna("").astype(str)
    return {str(a): [c.strip() for c in v.split(";") if c.strip()]
            for a, v in zip(df["anomaly_cid"].astype(str), lists)}


@st.cache_resource(show_spinner=False)
def load_nearest_kl(run_folder):
    """anomaly_kl: region_id -> ordered list of nearest reference (NORMAL) cids
    (from nearest_reference.csv)."""
    f = os.path.join(run_folder, "nearest_reference.csv")
    if not os.path.exists(f):
        return {}
    df = fast_read_csv(f)
    if "k" in df.columns:
        df = df.sort_values("k")
    out = {}
    for r, g in df.groupby("region_id"):
        out[int(r)] = [str(x) for x in g["ref_conn_id"].tolist()]
    return out


def nearest_normal_cids(kind, run, row, id_col, k=None):
    """Ordered nearest-normal conn_ids saved by the run for this anomaly; k=None -> ALL of them."""
    cid = str(row[id_col])
    if kind == "kde":
        return load_nearest_kde(run).get(cid, [])[:k]
    refs = load_nearest_kl(run)
    rid = pd.to_numeric(row.get("region_id", -1), errors="coerce")
    reg = int(rid) if pd.notna(rid) and rid >= 0 else -1
    lst = refs.get(reg, [])[:k]
    if not lst:
        nc = row.get("nearest_normal_cid")
        if isinstance(nc, str) and nc:
            lst = [nc]
    return lst


def _flow_axes(targets, flows, C, x_real, y_real):
    """Shared axis logic for the flow-comparison plots.
    X: unnormalized (x_real) = elapsed MINUTES from each flow's start, on ONE shared range [0, longest]
       so flows compare by LENGTH; normalized = index 0–1 (each flow stretched to the same width).
    Y: unnormalized (y_real) = real values on ONE shared range per channel so flows compare by MAGNITUDE;
       normalized = each flow rescaled 0–1 (shape only).
    Returns (xvals, yvals, xr, yr, xunit, xhover)."""
    def xvals(f):
        n = len(f["index"])
        if x_real:
            return (f["index"] - f["index"][0]).total_seconds().to_numpy() / 60.0   # minutes from start
        return np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(n)

    def yvals(f, ci):
        y = f["frame"][:, ci].astype(float)
        if y_real:
            return y
        lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
        return (y - lo) / (hi - lo) if hi > lo else np.zeros_like(y)

    if x_real:
        mx = max((float(xvals(flows[t["cid"]])[-1]) if len(flows[t["cid"]]["index"]) else 0.0) for t in targets)
        xr = [0.0, mx * 1.02] if mx > 0 else None
    else:
        xr = [0.0, 1.0]
    yr = {}
    if y_real:
        for ci in range(C):
            vals = np.concatenate([yvals(flows[t["cid"]], ci) for t in targets])
            vals = vals[np.isfinite(vals)]
            if vals.size:
                lo, hi = float(vals.min()), float(vals.max())
                pad = (hi - lo) * 0.05 or (abs(hi) * 0.05 or 1.0)
                yr[ci] = [lo - pad, hi + pad]
    xunit = "min from start" if x_real else "pos 0–1"
    xhover = "%{x:.1f} min" if x_real else "pos %{x:.2f}"
    return xvals, yvals, xr, yr, xunit, xhover


def plot_flows_grid(targets, flows, channels, row_h=95, col_w=240, overlay=False, x_real=True, y_real=True):
    """Compare a possible anomaly (red) with its normal flows (blue).
    Grid (default): one row per flow, one column per channel.
    overlay=True: one plot per CHANNEL with every flow overlaid (red anomaly over blue normals) ALIGNED
    AT THEIR START, with a legend. Axes follow the global Normalize toggles (see _flow_axes)."""
    targets = [t for t in targets if t["cid"] in flows]
    if not targets:
        return None
    C = len(channels)
    xvals, yvals, xr, yr, xunit, xhover = _flow_axes(targets, flows, C, x_real, y_real)

    if overlay:
        def _legname(t):
            return re.sub("<[^>]+>", " ", t["label"]).replace("  ", " ").strip()
        fig = make_subplots(rows=C, cols=1, subplot_titles=[pretty(c) for c in channels],
                            shared_xaxes=True, vertical_spacing=min(0.08, 0.5 / max(1, C)))
        for t in targets:
            f = flows[t["cid"]]; name = _legname(t); xf = xvals(f)
            for ci in range(C):
                fig.add_trace(go.Scatter(x=xf, y=yvals(f, ci), mode="lines",
                                         line=dict(color=t["color"], width=1.3), name=name, legendgroup=name,
                                         showlegend=(ci == 0),
                                         hovertemplate=f"{name}<br>{xhover}<br>%{{y:.4g}}<extra></extra>"),
                              row=ci + 1, col=1)
        for ci in range(C):
            if ci in yr:
                fig.update_yaxes(range=yr[ci], row=ci + 1, col=1)
            if xr is not None:
                fig.update_xaxes(range=xr, row=ci + 1, col=1)
        fig.update_xaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=8, color=TH["fg"]))
        fig.update_xaxes(title_text=xunit, title_font=dict(size=9, color=TH["fg"]), row=C)
        fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"],
                         tickfont=dict(size=8, color=TH["fg"]), zeroline=False)
        fig.update_annotations(font=dict(size=11, color=TH["fg"]))
        fig.update_layout(height=230 * C + 90, width=max(900, col_w * 3 + 150), margin=dict(l=55, r=15, t=70, b=40),
                          paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                          legend=dict(orientation="h", yanchor="bottom", y=1.015, x=0, font=dict(size=9)))
        return fig

    R = len(targets)
    height = row_h * R + 75
    left, right = 150, 10
    width = left + right + col_w * C
    fig = make_subplots(rows=R, cols=C, column_titles=[pretty(c) for c in channels],
                        vertical_spacing=min(0.5 / R, 26 / height), horizontal_spacing=0.03)
    # batch build (fast): traces carry their own axis refs and all per-cell axis settings go in ONE layout
    # update — per-cell add_trace(row, col) / update_xaxes(row, col) re-scan every axis each call (O(cells²)).
    traces, lay = [], {}
    for ri, t in enumerate(targets):
        f = flows[t["cid"]]; x = xvals(f)
        for ci in range(C):
            k = ri * C + ci + 1                    # make_subplots numbers cells row-major from 1
            sfx = "" if k == 1 else str(k)
            traces.append(go.Scatter(x=x, y=yvals(f, ci), mode="lines", line=dict(color=t["color"], width=1.2),
                                     hovertemplate=f"{xhover}<br>%{{y:.4g}}<extra></extra>",
                                     showlegend=False, xaxis="x" + sfx, yaxis="y" + sfx))
            ya = {}
            if ci in yr:
                ya["range"] = yr[ci]
            if ci == 0:
                ya["title"] = dict(text=t["label"], font=dict(size=9, color=t["color"]), standoff=2)
            if ya:
                lay["yaxis" + sfx] = ya
            if xr is not None:
                lay["xaxis" + sfx] = dict(range=xr)
    fig.add_traces(traces)
    fig.update_layout(lay)
    fig.update_xaxes(showticklabels=False, showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"])
    fig.update_xaxes(showticklabels=True, title_text=xunit, title_font=dict(size=8, color=TH["fg"]),
                     nticks=4, tickangle=0, tickfont=dict(size=8, color=TH["fg"]), row=R)
    fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], nticks=3,
                     tickfont=dict(size=8, color=TH["fg"]), zeroline=False)
    fig.update_annotations(font=dict(size=10, color=TH["fg"]))
    fig.update_layout(height=height, width=width, margin=dict(l=left, r=right, t=30, b=40),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="closest")
    return sync_x(fig)          # all cells share one time axis -> zoom any feature, every flow/feature follows


FLOW_TABLE_COLS = ["region_id", "router", "oui", "vendor", "split", "service", "protocol", "src_port", "dst_port",
                   "conn_direction", "is_iot"]


def prep_flow_df(df, parquet=None):
    """Normalise a flow table for the shared flow pages: a string `conn_id` (from conn_id or cid), a
    `router` (column, else the conn_id prefix) and protocol/ports looked up in the flow parquet when the
    results file doesn't carry them. Returns None if there is no id column."""
    if df is None or df.empty:
        return df
    d = df.copy()
    idc = next((c for c in ("conn_id", "cid") if c in d.columns), None)
    if idc is None:
        return None
    d["conn_id"] = d[idc].astype(str)
    # router: the results' own column where filled, else the conn_id prefix (<router>_<id>_<start ms>).
    # anomaly_kl writes a 'router' column that is empty, so empty / NaN values are filled too.
    pref = d["conn_id"].str.extract(r"^([0-9a-fA-F]{12})_", expand=False)
    if "router" in d.columns:
        r = d["router"].astype("string").str.strip()
        r = r.where(r.notna() & (r != "") & (r.str.lower() != "nan"))
        d["router"] = r.fillna(pref)
    else:
        d["router"] = pref
    d["router"] = d["router"].astype(object).where(d["router"].notna(), "(unknown)").astype(str)
    need = [c for c in ("protocol", "src_port", "dst_port") if c not in d.columns]
    if need and parquet and os.path.exists(parquet):
        mm = flow_meta_map(parquet)
        have = [c for c in need if c in getattr(mm, "columns", [])]
        if have:
            d = d.merge(mm[have], left_on="conn_id", right_index=True, how="left")
    return d


def _mix(values, top=3):
    """'a (95%); b (3%); c (2%)' — the same format the run uses for its *_mix / top_* columns."""
    vc = values.value_counts(normalize=True).head(top)
    return "; ".join(f"{k} ({v:.0%})" for k, v in vc.items())


# region_summary.csv columns not shown in the "What the flagged groups have in common" table
RSUM_HIDE = ["p_value", "share_of_divergence", "silhouette", "temporal_pattern_mix", "sync_jaccard",
             "frac_filter_marked"]


def fill_top_routers(rsum, adf):
    """region_summary.csv: fill an empty 'top_routers' from the routers of each region's flagged flows
    (anomaly_kl leaves it empty because its router column is empty; the router is the conn_id prefix)."""
    if "top_routers" not in rsum.columns or "region_id" not in rsum.columns or adf is None \
            or "region_id" not in adf.columns or "router" not in adf.columns:
        return rsum
    cur = rsum["top_routers"].astype("string").str.strip()
    empty = cur.isna() | (cur == "") | (cur.str.lower() == "nan")
    if not empty.any():
        return rsum
    rid = pd.to_numeric(adf["region_id"], errors="coerce")
    by_reg = {k: _mix(g["router"]) for k, g in adf.assign(_rid=rid).groupby("_rid")}
    out = rsum.copy()                                  # never modify the cached table
    fill = pd.to_numeric(out["region_id"], errors="coerce").map(by_reg)
    out["top_routers"] = out["top_routers"].astype(object).where(~empty.to_numpy(), fill)
    return out


def flow_pick_labels(a, score_col, score_label):
    """Labels for 'Pick a possible anomaly' (computed once per run, inside the cached page data)."""
    sv = pd.to_numeric(a[score_col], errors="coerce") if score_col in a.columns else pd.Series(np.nan, index=a.index)
    vend = (map_unique(a["oui"], oui_vendor).where(lambda x: x.astype(bool), a["oui"].astype(str))
            if "oui" in a.columns else pd.Series("", index=a.index))
    def col(c):
        return a[c].astype(str).where(a[c].notna(), "") if c in a.columns else pd.Series("", index=a.index)
    out = (a["conn_id"].str[:28] + " | " + score_label + "=" + sv.map(lambda v: f"{v:.3g}") + " | " + vend.astype(str)
           + " | " + col("protocol") + " " + col("src_port") + "→" + col("dst_port") + " " + col("service"))
    return out.str.rstrip()


def flow_page_metrics(all_df, adf):
    """The same four headline numbers on every flow page."""
    c = st.columns(4)
    c[0].metric("Flows analysed", f"{len(all_df):,}")
    c[1].metric("Possible anomalies", f"{len(adf):,}")
    n_reg = int(adf.loc[pd.to_numeric(adf.get("region_id", pd.Series(-1, index=adf.index)),
                                      errors="coerce").fillna(-1) >= 0, "region_id"].nunique()) \
        if "region_id" in adf.columns else 0
    c[2].metric("Groups of similar flows", f"{n_reg:,}")
    c[3].metric("Device makers flagged", f"{adf['oui'].nunique():,}" if "oui" in adf.columns else "—")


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


def flow_anomaly_table(adf, region_help=None):
    """The same '🔴 Possible anomalies' table on every flow page (flow columns only, no method scores)."""
    st.markdown("#### 🔴 Possible anomalies")
    st.caption("Each row is a flow flagged as a possible anomaly (all of them — scroll the table). Pick one "
               "below to see it next to its closest **normal** flows and judge what stands out.")
    t = add_vendor_col(adf)
    cols = ["conn_id"] + [c for c in FLOW_TABLE_COLS if c in t.columns]
    cfg = {}
    if region_help and "region_id" in cols:
        cfg["region_id"] = st.column_config.NumberColumn("region_id", help=region_help.replace("**", ""),
                                                         format="%d")
    st.dataframe(t[cols], use_container_width=True, height=300, hide_index=True, column_config=cfg or None)
    if region_help and "region_id" in cols:
        st.caption(region_help)


def flow_compare_section(*, adf, all_df, score_col, score_label, group_label, normals_fn, normals_note,
                         dist_scopes, flow_parquet, bin_freq, all_ch, key, dist_help=None, default_id=None):
    """Shared 'compare a possible anomaly with its closest normal flows' block — identical on the KL, KDE
    and KL-OUI pages. adf/all_df come from prep_flow_df (+ a `_group` column = device maker [· split]).
    normals_fn(row) -> ordered list of ALL available normal conn_ids for that anomaly.
    dist_scopes = {label: fn(row) -> (values, flagged_bool)} for the score distribution."""
    st.divider()
    st.markdown("### Compare a possible anomaly with its closest normal flows")
    flow_features_help()
    if not os.path.exists(flow_parquet):
        st.info("The flow data this analysis used isn't available, so the comparison can't be drawn.")
        return

    @fragment      # pickers re-render only THIS block, not the whole page
    def _block():
        channels = st.multiselect("Channels to show", all_ch, default=all_ch, key=key + "ch")
        if not channels:
            st.warning("Select at least one channel."); return
        a = adf.sort_values(score_col, ascending=False) if score_col in adf.columns else adf
        c1, c2 = st.columns([1, 2])
        sel_router = c1.selectbox("Router", ["All"] + sorted(a["router"].dropna().unique()), key=key + "router",
                                  help="Show only flows from one router (conn_id prefix).")
        if sel_router != "All":
            a = a[a["router"] == sel_router]
        sel_group = c2.selectbox(group_label, ["All"] + sorted(a["_group"].dropna().unique()), key=key + "group",
                                 help="Device maker = the OUI (first 3 bytes of the MAC) with its vendor name.")
        if sel_group != "All":
            a = a[a["_group"] == sel_group]
        if a.empty:
            st.info("No possible anomalies for this router / device maker."); return
        labs = (a["_label"] if "_label" in a.columns else flow_pick_labels(a, score_col, score_label)).tolist()
        # open on the configured default flow (DEFAULT_PICK) when it is in the list, else the top one
        d_idx = 0
        if default_id:
            hit = np.flatnonzero(a["conn_id"].str.startswith(default_id).to_numpy())
            d_idx = int(hit[0]) if len(hit) else 0
        sel = st.selectbox("Pick a possible anomaly to investigate", labs, index=d_idx,
                           key=f"{key}pick_{default_id or ''}")   # each run opens on its own default flow
        st.caption(f"{len(labs):,} possible anomalies match the filters (type in the box to search by id, "
                   f"vendor, protocol or port).")
        row = a.iloc[labs.index(sel)]
        a_cid = str(row["conn_id"])
        sval = float(pd.to_numeric(row.get(score_col, np.nan), errors="coerce"))

        avail = [c for c in dict.fromkeys(str(x) for x in normals_fn(row)) if c != a_cid]
        n_av = len(avail)
        if n_av > 1:
            kk = key + "k"
            # every newly selected flow starts at DEFAULT_N_NORMALS (10); moving the slider only affects
            # the flow currently shown
            if kk not in st.session_state or st.session_state.get(key + "k_flow") != a_cid:
                st.session_state[kk] = min(DEFAULT_N_NORMALS, n_av)
                st.session_state[key + "k_flow"] = a_cid
            elif st.session_state[kk] > n_av:
                st.session_state[kk] = n_av
            k = st.slider("How many normal flows to compare against", 1, n_av, key=kk,
                          help=f"{n_av} normal flows are available for this flow ({normals_note}). No other cap.")
        else:
            k = n_av
        normals = avail[:k]
        frames = get_flow_frames(flow_parquet, [a_cid] + normals, channels, bin_freq=bin_freq)
        if a_cid not in frames:
            st.warning(f"The flow `{a_cid}` is not in the flow data parquet — can't draw it. "
                       f"Check that the parquet is the one this run used."); return
        dur_a = _fmt_dur(frames[a_cid]["index"][-1] - frames[a_cid]["index"][0])
        vend_a = oui_vendor(row.get("oui", ""))
        targets = [{"cid": a_cid, "color": TH["kde"],
                    "label": f"<b>🔴 POSSIBLE ANOMALY</b><br>{frames[a_cid]['protocol']} "
                             f"{frames[a_cid]['src_port']}→{frames[a_cid]['dst_port']}"
                             f"{'<br>' + vend_a if vend_a else ''}<br>⏱ {dur_a} · {score_label}={sval:.3g}"}]
        for i, nc in enumerate(normals):
            if nc in frames:
                fdn = frames[nc]
                targets.append({"cid": nc, "color": TH["normal"],
                                "label": f"🔵 normal #{i+1}<br>{fdn['protocol']} {fdn['src_port']}→{fdn['dst_port']}"})
        overlay = bool(st.session_state.get("_overlay", False))
        gx = not bool(st.session_state.get("_normx", False))   # X/Y from the global Chart controls
        gy = not bool(st.session_state.get("_normy", False))
        st.markdown(f"#### 🔴 Possible anomaly  vs  🔵 {len(targets) - 1} normal flows (reference)")
        st.caption(("**Red = the possible anomaly, blue = its normal flows**, overlaid and aligned at their "
                    "start — compare the shapes directly." if overlay else
                    "**Top row (red) = the possible anomaly.** The blue rows below are its closest normal "
                    "flows. X = minutes from each flow's start; all cells share one zoom — zoom any feature "
                    "and every flow/feature follows. Normalization/overlay are in Chart controls."))
        fig = plot_flows_grid(targets, frames, channels, overlay=overlay, x_real=gx, y_real=gy)
        if fig is not None:
            show_scroll(fig, fit=overlay, prenorm=True)   # grid already applied X/Y normalization
        if not avail:
            st.info("No normal reference flows are available for this flow in this run.")
        else:
            missing = sum(1 for nc in normals if nc not in frames)
            if missing:
                st.caption(f"({missing} of the {len(normals)} normal flows were not found in the parquet.)")

        st.markdown("#### 📊 Where this flow sits in the score distribution")
        names = list(dist_scopes)
        scope = (st.radio("Distribution over", names, horizontal=True, key=key + "scope", help=dist_help)
                 if len(names) > 1 else names[0])
        vals, flg = dist_scopes[scope](row)
        vals = pd.to_numeric(pd.Series(vals), errors="coerce").to_numpy(dtype=float)
        flg = np.asarray(flg, dtype=bool)
        thr = float(np.nanmin(vals[flg])) if flg.any() and np.isfinite(vals[flg]).any() else None
        render_score_distribution(vals, flg, score_label, thr=thr, thr_label="lowest flagged",
                                  sel=sval, sel_label="this flow",
                                  title=f"Distribution of {score_label} — {scope}")

        with st.expander("🔍 See the possible anomaly on its own (larger)"):
            t = {"cid": a_cid, "d": sval, "tag": "🔴 POSSIBLE ANOMALY"}
            show(plot_flow_detail(t, frames[a_cid], channels, TH["kde"], holdout=0))

        if sel_router != "All":
            rt = all_df[all_df["router"] == sel_router].copy()
            rt.insert(1, "possible anomaly", rt["_flag"].map({True: "yes", False: ""}))
            rt = add_vendor_col(rt.sort_values("_flag", ascending=False))
            cols = ["conn_id", "possible anomaly"] + [c for c in FLOW_TABLE_COLS if c in rt.columns]
            with st.expander(f"All flows on router `{sel_router}` ({len(rt):,}) — possible anomalies first"):
                st.dataframe(rt[cols], use_container_width=True, height=280, hide_index=True)

    _block()


@st.cache_resource(show_spinner="Preparing this run…")
def flow_page_data(run, flow_parquet, score_col, score_label):
    """Everything the KL / KDE flow page derives from the run, computed ONCE per (run, parquet) and shared
    read-only across reruns: (all flows, possible anomalies with group + picker labels)."""
    sc = flow_load_scores(run)
    all_df = prep_flow_df(sc, flow_parquet)
    if all_df is None:
        return None, None
    all_df["_flag"] = flag_mask(sc).to_numpy()
    anomdf = read_csv_cached(os.path.join(run, "anomalous_flows.csv"))
    adf = prep_flow_df(anomdf, flow_parquet) if not anomdf.empty else None
    if adf is None or adf.empty:
        adf = all_df[all_df["_flag"]].copy()
    # make sure the score + device maker are on the anomaly rows (anomalous_flows.csv may lack them)
    for col in (score_col, "oui", "region_id"):
        if col not in adf.columns and col in all_df.columns:
            adf = adf.merge(all_df[["conn_id", col]].drop_duplicates("conn_id"), on="conn_id", how="left")
    adf["_group"] = map_unique(adf["oui"], oui_label) if "oui" in adf.columns else "(device maker unknown)"
    # "possible anomaly" everywhere on the page = exactly the rows of the table (anomalous_flows.csv)
    all_df["_flag"] = all_df["conn_id"].isin(set(adf["conn_id"]))
    if "oui" not in all_df.columns and "oui" in adf.columns:
        all_df = all_df.merge(adf[["conn_id", "oui"]].drop_duplicates("conn_id"), on="conn_id", how="left")
    adf = adf.sort_values(score_col, ascending=False).reset_index(drop=True) if score_col in adf.columns else adf
    adf["_label"] = flow_pick_labels(adf, score_col, score_label)
    return all_df, adf


def page_flow_experiment(title, subtitle, default_runs, runs_label, score_col, score_label, nearest_kind):
    st.title(title)
    st.caption(subtitle)
    page_help("kl_flows" if nearest_kind == "kl" else "kde_flows")
    color_legend("flows")
    run = pick_run(default_runs, nearest_kind)
    if run is None:
        st.warning(NO_RUN_MSG); return

    sc = flow_load_scores(run)
    if sc.empty:
        st.warning("No scores.csv in this run (it may be an incomplete run)."); return
    if score_col not in sc.columns:
        score_col = next((c for c in ("D_i", "neg_log_density") if c in sc.columns), score_col)
    del sc
    cfg = read_config(run)
    bin_freq = str(cfg.get("bin", "1min"))
    flow_parquet = resolve_parquet(DATA_DIR, resolve_flow_parquet(cfg), patterns=["new_data_aggregated_*.parquet"])

    all_df, adf = flow_page_data(run, flow_parquet, score_col, score_label)
    if all_df is None:
        st.warning("scores.csv has no conn_id/cid column."); return

    flow_page_metrics(all_df, adf)
    flow_anomaly_table(adf, REGION_HELP.get(nearest_kind))
    rsum = read_csv_cached(os.path.join(run, "region_summary.csv"))
    if not rsum.empty:
        rsum = fill_top_routers(rsum, adf).drop(columns=RSUM_HIDE, errors="ignore")
        with st.expander("What the flagged groups have in common (services, destinations, verdict)"):
            st.dataframe(rsum, use_container_width=True, height=280)

    def normals_fn(row):
        return nearest_normal_cids(nearest_kind, run, row, "conn_id", None)

    def scope_all(row):
        return all_df[score_col], all_df["_flag"]

    def scope_oui(row):
        if "oui" not in all_df.columns:
            return scope_all(row)
        m = all_df["oui"].astype(str) == str(row.get("oui"))
        return all_df.loc[m, score_col], all_df.loc[m, "_flag"]

    scopes = {"all flows in this run": scope_all}
    if "oui" in all_df.columns:
        scopes["same device maker (OUI)"] = scope_oui
    flow_compare_section(
        adf=adf, all_df=all_df, score_col=score_col, score_label=score_label,
        group_label="Device maker (OUI · vendor)", normals_fn=normals_fn,
        normals_note=("nearest normal flows saved by the run" if nearest_kind == "kde"
                      else "nearest reference flows of its region, saved by the run"),
        dist_scopes=scopes, flow_parquet=flow_parquet, bin_freq=bin_freq,
        all_ch=config_channels(cfg, ("packet_count",)), key=f"{nearest_kind}_",
        default_id=run_rule_default(run, nearest_kind) or DEFAULT_PICK.get(nearest_kind),
        dist_help=("**all flows in this run** — every scored flow.  \n"
                   "**same device maker (OUI)** — only flows of the same device maker as the selected flow."))


def page_kl():
    page_flow_experiment(
        "Flows · KL — distribution distance",
        "Whole connections whose behaviour differs most from the normal baseline (anomaly_kl.py). "
        "Pick a possible anomaly to compare it against its closest normal flows.",
        DEF_KL_RUNS, "Runs dir (results/anomaly_kl)", "D_i", "D_i", nearest_kind="kl")


def page_kde():
    page_flow_experiment(
        "Flows · KDE — density",
        "Whole connections that sit far from the bulk of normal traffic (kde_anomaly.py). "
        "Pick a possible anomaly to compare it against its closest normal flows.",
        DEF_KDE_RUNS, "Runs dir (results/kde)", "neg_log_density", "−log density", nearest_kind="kde")


# ============================================================================
# PAGE — KL per-split flows   [results/anomaly_kl_oui/<run>/split*/scores_all.csv]
# ============================================================================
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


def split_read_summary(run_folder, split):
    path = os.path.join(run_folder, split, "summary.txt")
    channels = ["packet_count", "mean_iat", "mean_packet_size"]
    holdout = 30
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.startswith("channels:"):
                    s = line.split("channels:")[1].strip().strip("[]").replace("'", "")
                    channels = [c.strip() for c in s.split(",") if c.strip()]
                if "holdout" in line:
                    parts = line.split()
                    try:
                        holdout = int(parts[parts.index("holdout") + 1])
                    except Exception:
                        pass
    return channels, holdout


@st.cache_resource(show_spinner="Preparing this run…")
def kloui_page_data(run, flow_parquet):
    """KL-OUI page data computed ONCE per (run, parquet), shared read-only: (all flows, possible anomalies)."""
    all_df = prep_flow_df(split_load_scores(run), flow_parquet)
    if all_df is None:
        return None, None
    all_df["_flag"] = map_unique(all_df["sig_anomaly"],
                                 lambda v: str(v).strip().lower() in ("true", "1", "1.0")).astype(bool)
    _ol = map_unique(all_df["oui"], oui_label) if "oui" in all_df.columns else pd.Series("", index=all_df.index)
    all_df["_group"] = _ol + " (" + all_df["split"].astype(str) + ")"
    adf = all_df[all_df["_flag"]].sort_values("D_i", ascending=False).reset_index(drop=True)
    adf["_label"] = flow_pick_labels(adf, "D_i", "D_i")
    return all_df, adf


def page_kl_split():
    """KL per device maker (OUI) — SAME layout as the KL / KDE flow pages (shared helpers), with the
    device maker + data split as the grouping."""
    st.title("Flows · KL per device maker (OUI)")
    st.caption("KL difference score computed separately for each **device maker (OUI)** and data **split** "
               "(anomaly_kl_oui). Pick a possible anomaly to compare it against the closest normal flows of the "
               "same device maker.")
    page_help("kl_split")
    color_legend("flows")
    run = pick_run(DEF_SPLIT_RUNS, "kloui")
    if run is None:
        st.warning(NO_RUN_MSG); return
    flow_parquet = resolve_parquet(DATA_DIR, DEF_FLOW_PARQUET, patterns=["new_data_aggregated_*.parquet"])

    scores = split_load_scores(run)
    if scores.empty:
        st.warning("No split*/scores_all.csv in this run."); return
    if "sig_anomaly" not in scores.columns:
        st.warning("scores_all.csv has no sig_anomaly column — unexpected format."); return
    all_df, adf = kloui_page_data(run, flow_parquet)
    if all_df is None:
        st.warning("scores_all.csv has no cid column."); return

    flow_page_metrics(all_df, adf)
    flow_anomaly_table(adf)

    # channels: union over the splits' summary.txt (each split records the channels it used)
    all_ch = []
    for sp in sorted(all_df["split"].dropna().unique()):
        for ch in split_read_summary(run, sp)[0]:
            if ch not in all_ch:
                all_ch.append(ch)

    def normals_fn(row):
        """Reference normals of the SAME device maker + split, closest to the threshold first."""
        m = ((all_df["oui"].astype(str) == str(row.get("oui"))) & (all_df["split"] == row["split"]) &
             (~all_df["_flag"]))
        if "set" in all_df.columns:
            m &= all_df["set"].astype(str) == "A"
        return all_df[m].sort_values("D_i", ascending=False)["conn_id"].tolist()

    def scope_group(row):
        m = (all_df["oui"].astype(str) == str(row.get("oui"))) & (all_df["split"] == row["split"])
        return all_df.loc[m, "D_i"], all_df.loc[m, "_flag"]

    def scope_split(row):
        m = all_df["split"] == row["split"]
        return all_df.loc[m, "D_i"], all_df.loc[m, "_flag"]

    def scope_all(row):
        return all_df["D_i"], all_df["_flag"]

    flow_compare_section(
        adf=adf, all_df=all_df, score_col="D_i", score_label="D_i",
        group_label="Device maker (OUI · vendor) · split", normals_fn=normals_fn,
        normals_note="normal flows of the same device maker and split, closest to the threshold first",
        dist_scopes={"same device maker · split": scope_group, "whole split": scope_split,
                     "all flows in this run": scope_all},
        flow_parquet=flow_parquet, bin_freq="1min", all_ch=all_ch or ["packet_count"], key="kloui_",
        default_id=DEFAULT_PICK.get("kloui"),
        dist_help=("**same device maker · split** — only the flows of this OUI in this split: the group whose "
                   "baseline the flow's D_i was computed against (the fairest comparison).  \n"
                   "**whole split** — every device maker in this split: how the flow ranks among all flows of that "
                   "split.  \n"
                   "**all flows in this run** — every split together; the splits have different baselines and "
                   "thresholds, so use it only as overall context."))


# ============================================================================
# PAGE — Forecast sliding-window anomalies   [forecast_sliding_anomaly.py]
# ============================================================================
@st.cache_data(show_spinner=False)
def sliding_list(runs_dir):
    """Every series with a sliding_scores.csv -> (connection, target, path)."""
    rows = []
    if os.path.isdir(runs_dir):
        for conn in sorted(os.listdir(runs_dir)):
            cdir = os.path.join(runs_dir, conn)
            if not os.path.isdir(cdir):
                continue
            for tgt in sorted(os.listdir(cdir)):
                f = os.path.join(cdir, tgt, "sliding_scores.csv")
                if os.path.exists(f):
                    rows.append((conn, tgt, f))
    return pd.DataFrame(rows, columns=["connection", "target", "path"])


@st.cache_data(show_spinner=False)
def sliding_index(runs_dir):
    """Map (connection, target) -> {representation_tag: scores_path} across ALL representation
    folders. The same flow (same conn_id) appears under several reps (flow 1min / 5min), so this
    lets the dashboard show one flow's anomalies side by side across representations."""
    idx = {}
    for tag, tdir in sliding_reps(runs_dir):
        for conn in sorted(os.listdir(tdir)):
            cdir = os.path.join(tdir, conn)
            if not os.path.isdir(cdir):
                continue
            for tgt in sorted(os.listdir(cdir)):
                f = os.path.join(cdir, tgt, "sliding_scores.csv")
                if os.path.exists(f):
                    idx.setdefault((conn, tgt), {})[tag] = f
    return idx


@st.cache_data(show_spinner=False)
def sliding_reps(runs_dir):
    """Representation folders under results/sliding (one per run tag: mode + data + C/H).
    Falls back to a single '(all)' entry for the older flat layout."""
    reps = []
    if not os.path.isdir(runs_dir):
        return reps
    for tag in sorted(os.listdir(runs_dir)):
        tdir = os.path.join(runs_dir, tag)
        if os.path.isdir(tdir) and glob.glob(os.path.join(tdir, "*", "*", "sliding_scores.csv")):
            reps.append((tag, tdir))
    if not reps and glob.glob(os.path.join(runs_dir, "*", "*", "sliding_scores.csv")):
        reps.append(("(all)", runs_dir))
    return reps


@st.cache_data(show_spinner=False)
def sliding_summary(runs_dir):
    dfs = []
    for f in glob.glob(os.path.join(runs_dir, "summary*.csv")):   # summary.csv (per-tag) or summary_*.csv (old)
        try:
            dfs.append(pd.read_csv(f))
        except Exception:
            pass
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _as_bool(v):
    """Vectorized 'True'/'1'/'1.0' -> bool for a flag column (already-bool columns pass through)."""
    if v.dtype == bool:
        return v
    return v.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))


@st.cache_data(show_spinner=False)
def sliding_load_scores(path):
    df = fast_read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    for c in df.columns:
        if c.startswith("is_anom"):
            df[c] = _as_bool(df[c])
    return df


def sliding_plot(df, flag_col, title, col_w=1400, row_h=560):
    fig = go.Figure()
    # only the real series shape + anomaly points (forecast line and prediction band removed as unhelpful)
    fig.add_trace(GL(x=df["datetime"], y=df["truth"], mode="lines",
                     line=dict(color=TH["normal"], width=1), name="actual",
                     hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.4g}<extra></extra>"))
    if flag_col in df.columns and df[flag_col].any():
        a = df[df[flag_col]]
        fig.add_trace(GL(x=a["datetime"], y=a["truth"], mode="markers",
                         marker=dict(color=TH["kde"], size=9, symbol="circle-open", line=dict(width=2)),
                         name=f"anomaly ({int(df[flag_col].sum())})",
                         hovertemplate="anomaly<br>%{x|%m-%d %H:%M}<br>%{y:.4g}<extra></extra>"))
    fig.update_xaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=9, color=TH["fg"]))
    fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=9, color=TH["fg"]), zeroline=False)
    fig.update_layout(height=row_h, width=col_w, margin=dict(l=55, r=15, t=78, b=35),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.015, x=0, xanchor="left",
                                  font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                      title=dict(text=title, x=0, xanchor="left", xref="paper", y=1, yanchor="top",
                                 yref="container", pad=dict(t=6), font=dict(size=12, color=TH["fg"])))
    return fig


@st.cache_data(show_spinner=False)
def sliding_load_series(series_dir):
    f = os.path.join(series_dir, "sliding_series.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    d = pd.read_csv(f)
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    return d


@st.cache_data(show_spinner=False)
def sliding_load_meta(series_dir):
    f = os.path.join(series_dir, "sliding_meta.json")
    try:
        return json.load(open(f)) if os.path.exists(f) else {}
    except Exception:
        return {}


def sliding_windows_plot(series_df, stream, meta, flag_col, sel_win, title, col_w=1400, row_h=560):
    """Zoom to ONE window only: the blue actual line over context + horizon, with red ○ anomaly
    markers on the horizon. Forecast line and prediction band were removed as unhelpful; nothing
    outside this window is drawn."""
    def _as_int(v, d=0):
        try:
            return int(v)
        except (TypeError, ValueError):
            return d
    # context/horizon can be absent or null depending on windowing: 'full' stores C_eff instead of
    # context, and some runs omit them — coerce defensively so int(None) never crashes the page.
    C = _as_int(meta.get("context", meta.get("C_eff")), 0)
    H = _as_int(meta.get("horizon"), 0)
    starts = meta.get("starts", []) or []
    t = series_df["datetime"].to_numpy()
    if "actual" in series_df.columns:
        y = series_df["actual"].to_numpy()
    elif meta.get("target") in series_df.columns:
        y = series_df[meta["target"]].to_numpy()
    else:
        y = np.zeros(len(t))
    n = len(t)
    fig = go.Figure()
    if not starts or sel_win is None or not (0 <= sel_win < len(starts)) or n == 0:
        fig.update_layout(height=row_h, width=col_w, paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"],
                          title=dict(text="No window to show for this series.", font=dict(size=12, color=TH["fg"])))
        return fig
    # window start index: accept an integer bin index OR a timestamp (locate it in t)
    s = starts[sel_win]
    if isinstance(s, (int, np.integer, float)) and not isinstance(s, bool):
        s = int(s)
    else:
        try:
            s = int(np.searchsorted(t, np.datetime64(pd.to_datetime(s))))
        except Exception:
            s = _as_int(s, 0)
    s = max(0, min(n - 1, s))
    c0 = max(0, s - C) if C > 0 else 0               # context [c0, s); C unknown (full) -> all before s
    c1 = s
    h0 = s
    h1 = min(n, s + H) if H > 0 else n               # horizon [s, h1); H unknown -> to end of series
    if h1 <= h0:
        h1 = min(n, h0 + 1)

    # horizon rows of THIS window only (window column is reliable for non-overlapping windows)
    if "window" in stream.columns:
        hz = stream[stream["window"] == sel_win]
    else:
        hz = stream[(stream["datetime"] >= t[h0]) & (stream["datetime"] <= t[h1 - 1])]

    # actual (blue) over context + horizon — only the real series shape
    fig.add_trace(GL(x=t[c0:h1], y=y[c0:h1], mode="lines+markers", line=dict(color=TH["normal"], width=1.5),
                     marker=dict(size=4), name="actual",
                     hovertemplate="%{x|%m-%d %H:%M}<br>actual %{y:.4g}<extra></extra>"))
    # anomaly points — horizon only (forecast line + prediction band removed as unhelpful)
    if len(hz):
        if flag_col and flag_col in hz.columns and hz[flag_col].any():
            a = hz[hz[flag_col]]
            fig.add_trace(GL(x=a["datetime"], y=a["truth"], mode="markers",
                             marker=dict(color=TH["kde"], size=11, symbol="circle-open", line=dict(width=2)),
                             name=f"anomaly ({int(hz[flag_col].sum())})",
                             hovertemplate="anomaly<br>%{x|%m-%d %H:%M}<br>%{y:.4g}<extra></extra>"))
    # the two regions, CONTIGUOUS (the boundary is the first forecast bin), in neutral colours so they never
    # read as "anomaly": grey = context (what the model sees), amber = horizon (what it predicts).
    n_ctx, n_hz = c1 - c0, h1 - h0
    t_end = t[min(len(t) - 1, h1 - 1)]
    if n_ctx > 0:
        fig.add_vrect(x0=t[c0], x1=t[h0], fillcolor=CTX_FILL, line_width=0, layer="below")
        fig.add_annotation(x=t[c0], y=1, xref="x", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                           text=f"<b>CONTEXT</b> · {n_ctx} bins", font=dict(size=11, color=TH["fg"]),
                           bgcolor="rgba(0,0,0,0)")
    fig.add_vrect(x0=t[h0], x1=t_end, fillcolor=HZ_FILL, line_width=0, layer="below")
    fig.add_annotation(x=t[h0], y=1, xref="x", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                       text=f" <b>HORIZON</b> · {n_hz} bins", font=dict(size=11, color=TH["fg"]))
    fig.add_shape(type="line", x0=t[h0], x1=t[h0], y0=0, y1=1, xref="x", yref="paper",
                  line=dict(color=HZ_EDGE, width=1.5))
    # legend entries for the two regions (shapes don't appear in a legend on their own)
    if n_ctx > 0:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"context — {n_ctx} past bins the model sees",
                                 marker=dict(symbol="square", size=13, color=CTX_LEG)))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                             name=f"horizon — {n_hz} bins it predicts (only these are scored)",
                             marker=dict(symbol="square", size=13, color=HZ_LEG)))
    fig.update_xaxes(range=[t[c0], t_end], showgrid=True, gridcolor=TH["grid"],
                     linecolor=TH["grid"], tickfont=dict(size=9, color=TH["fg"]))
    fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"], tickfont=dict(size=9, color=TH["fg"]), zeroline=False)
    fig.update_layout(height=row_h, width=col_w, margin=dict(l=55, r=15, t=78, b=35),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.015, x=0, xanchor="left",
                                  font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                      title=dict(text=title, x=0, xanchor="left", xref="paper", y=1, yanchor="top",
                                 yref="container", pad=dict(t=6), font=dict(size=12, color=TH["fg"])))
    return fig


def sliding_features_plot(series_df, stream, flag_col, channels, target, title, col_w=1400):
    """One stacked row per feature channel (shared x). Only the target row carries the forecast
    band + red ○ anomaly markers; the other channels are drawn for reference (actual only)."""
    chans = [target] + [c for c in channels if c != target]
    n = len(chans)
    titles = [(f"★ {c}  —  anomalies" if c == target else c) for c in chans]
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, subplot_titles=titles,
                        vertical_spacing=min(0.07, 0.5 / max(1, n)))
    for i, ch in enumerate(chans, start=1):
        if ch == target:
            # only the real series shape + anomaly points (forecast line + prediction band removed)
            yact = series_df[ch] if ch in series_df.columns else series_df.get("actual")
            fig.add_trace(GL(x=series_df["datetime"], y=yact, mode="lines",
                             line=dict(color=TH["normal"], width=1), name="actual",
                             hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.4g}<extra></extra>"), row=i, col=1)
            if flag_col and flag_col in stream.columns and stream[flag_col].any():
                a = stream[stream[flag_col]]
                fig.add_trace(GL(x=a["datetime"], y=a["truth"], mode="markers",
                                 marker=dict(color=TH["kde"], size=8, symbol="circle-open", line=dict(width=2)),
                                 name=f"anomaly ({int(stream[flag_col].sum())})",
                                 hovertemplate="anomaly<br>%{x|%m-%d %H:%M}<br>%{y:.4g}<extra></extra>"),
                              row=i, col=1)
        else:
            fig.add_trace(GL(x=series_df["datetime"], y=series_df[ch], mode="lines",
                             line=dict(color=TH["fg"], width=1), name=ch, showlegend=False, opacity=0.85,
                             hovertemplate="%{x|%m-%d %H:%M}<br>%{y:.4g}<extra></extra>"), row=i, col=1)
        fig.update_yaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"],
                         tickfont=dict(size=9, color=TH["fg"]), zeroline=False, row=i, col=1)
    fig.update_xaxes(showgrid=True, gridcolor=TH["grid"], linecolor=TH["grid"],
                     tickfont=dict(size=9, color=TH["fg"]))
    fig.update_layout(height=max(320, 185 * n), width=col_w, margin=dict(l=55, r=15, t=55, b=35),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.015, x=0, font=dict(size=10)),
                      title=dict(text=title, font=dict(size=12, color=TH["fg"])))
    for ann in fig.layout.annotations:          # subplot titles -> theme color, smaller
        ann.font = dict(size=11, color=TH["fg"])
    return fig


def sliding_live_flags(df, live):
    """Recompute an is_anom boolean array from the STORED raw columns, live in-app, no re-run.
       live = {"mode": "error", "val": tau}       -> normalized forecast error > tau
              {"mode": "interval", "val": k}       -> truth outside the interval widened/narrowed by k
    Methods 1/3/4 use expanding baselines that are not stored, so they can't be retuned exactly;
    these two knobs are fully reconstructable from truth/pred/lower/upper (+ the saved score)."""
    if live["mode"] == "error":
        sc = next((df[c] for c in df.columns if c.startswith("score_m")), None)
        if sc is None:
            d = (df["truth"] - df["pred"]).abs()
            sc = d / (d.max() + 1e-9)
        return (sc.to_numpy() > live["val"])
    k = live["val"]
    up = df["pred"] + k * (df["upper"] - df["pred"])
    lo = df["pred"] - k * (df["pred"] - df["lower"])
    return ((df["truth"] > up) | (df["truth"] < lo)).to_numpy()


def sliding_consensus_flags(df, methods, min_votes):
    """Recompute consensus live: flag where at least `min_votes` of the SELECTED methods
    (restricted to those present in df) agree. Returns (bool array, methods_used, k) or None."""
    present = [m for m in methods if f"is_anom_{m}" in df.columns]
    if not present:
        return None
    votes = sum(df[f"is_anom_{m}"].astype(int) for m in present)
    k = min(min_votes, len(present))
    return (votes >= k).to_numpy(), present, k


def sliding_cap(is_anom, score, frac):
    """Keep at most frac*N flags, the highest-scoring ones (port of cap_by_fraction)."""
    if not frac or frac <= 0:
        return is_anom
    cap = max(1, int(np.ceil(frac * len(is_anom))))
    idx = np.flatnonzero(is_anom)
    if len(idx) <= cap:
        return is_anom
    keep = idx[np.argsort(score[idx])[::-1][:cap]]
    out = np.zeros_like(is_anom)
    out[keep] = True
    return out


def sliding_detect_all(truth, pred, lower, upper, y_range, th):
    """Vectorized, faithful port of forecast_sliding_anomaly.detect() for ALL methods m0..m5,
    recomputed live from the stored truth/pred/lower/upper. O(n) (the script's loop is O(n^2)),
    so it is fast enough to update on every slider move. th keys: interval, normdiff, z, mae_k,
    mape_k, mape_min."""
    truth = np.asarray(truth, float); pred = np.asarray(pred, float)
    lower = np.asarray(lower, float); upper = np.asarray(upper, float)
    n = len(truth)
    if n == 0:
        return {m: np.zeros(0, bool) for m in ["m0", "m1", "m2", "m3", "m4", "m5"]}
    diff = np.abs(truth - pred)
    eps = 1e-2
    yr = y_range + 1e-5
    f = float(th.get("interval", 1.0))                       # widen/narrow the interval for m0/m5
    up = pred + f * (upper - pred)
    lo = pred - f * (pred - lower)
    m0 = (truth > up + eps) | (truth < lo - eps)
    m2 = (diff >= eps) & (diff / yr > th["normdiff"])
    m5 = m0 & m2
    cnt = np.arange(n, dtype=float)                          # #previous points seen at index i

    def prev_sum(v):
        c = np.cumsum(v); ps = np.empty(n); ps[0] = 0.0; ps[1:] = c[:-1]
        return ps

    # m1: expanding z-score of squared error (baseline over all previous points, ddof=1)
    se = diff * diff
    ps = prev_sum(se); ps2 = prev_sum(se * se)
    mean_se = np.divide(ps, cnt, out=np.zeros(n), where=cnt > 0)
    var = np.divide(ps2 - np.divide(ps ** 2, np.where(cnt > 0, cnt, 1)),
                    np.where(cnt > 1, cnt - 1, 1), out=np.zeros(n), where=cnt > 1)
    std_se = np.sqrt(np.clip(var, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        zsc = np.where(std_se > 0, (se - mean_se) / np.where(std_se > 0, std_se, 1), 0.0)
    base = (diff >= eps) & (cnt >= 2)
    m1 = base & (((std_se > 0) & (zsc > th["z"])) | ((std_se <= 0) & (se > mean_se)))
    # m3: expanding MAE ratio
    mae_prev = np.divide(prev_sum(diff), cnt, out=np.zeros(n), where=cnt > 0)
    m3 = np.zeros(n, bool)
    e1 = (diff >= eps) & (cnt == 1); m3[e1] = diff[e1] > th["mae_k"] * mae_prev[e1]
    g2 = (diff >= eps) & (cnt >= 2); m3[g2] = (mae_prev[g2] > 0) & (diff[g2] > th["mae_k"] * mae_prev[g2])
    # m4: expanding MAPE
    ape = diff / (np.abs(truth) + 1e-5)
    mape_prev = np.divide(prev_sum(ape), cnt, out=np.zeros(n), where=cnt > 0)
    m4 = np.zeros(n, bool)
    e1 = (diff >= eps) & (cnt == 1); m4[e1] = (ape[e1] > th["mape_k"] * mape_prev[e1]) & (ape[e1] > th["mape_min"])
    g2 = (diff >= eps) & (cnt >= 2); m4[g2] = (mape_prev[g2] > 0) & (ape[g2] > th["mape_k"] * mape_prev[g2]) & (ape[g2] > th["mape_min"])
    return {"m0": m0, "m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5}


def sliding_apply_live(df, sdf_full, live_th):
    """Rewrite df's is_anom_m0..m5 + is_anom_consensus in place from a live threshold set."""
    if not {"truth", "pred", "lower", "upper"}.issubset(df.columns):
        return df
    if "actual" in sdf_full.columns and not sdf_full.empty:
        y_range = float(sdf_full["actual"].max() - sdf_full["actual"].min())
    else:
        y_range = float(df["truth"].max() - df["truth"].min())
    flags = sliding_detect_all(df["truth"], df["pred"], df["lower"], df["upper"], y_range, live_th)
    diff = (df["truth"] - df["pred"]).abs().to_numpy()
    for mname, arr in flags.items():
        df[f"is_anom_{mname}"] = sliding_cap(arr, diff, live_th.get("cap_frac", 0.0))
    cm = [m for m in live_th.get("cons_methods", ["m0", "m1", "m2", "m3", "m4", "m5"]) if f"is_anom_{m}" in df.columns]
    if cm:
        votes = sum(df[f"is_anom_{m}"].astype(int) for m in cm)
        k = min(live_th.get("cons_min", 2), len(cm))
        df["is_anom_consensus"] = (votes >= k)
    return df


@fragment
def sliding_render_series(scores_path, sel_flag, label, key_prefix="", allow_windows=True,
                          live=None, cons=None, live_th=None):
    """Metrics row + whole-series/windows plot for ONE series. Reused by both the
    single-representation view and the per-flow cross-representation comparison.
    If `live_th` is given, EVERY method (m0..m5) and the consensus are recomputed in-app at those
    thresholds — all metrics/plots update live. `live`/`cons` are the older single-flag knobs."""
    df = sliding_load_scores(scores_path)
    series_dir = os.path.dirname(scores_path)
    meta = sliding_load_meta(series_dir)
    sdf_full = sliding_load_series(series_dir)
    target = meta.get("target", "packet_count")
    # ONLY the channels that were fed to the multivariate model (recorded in meta["channels"]).
    # Never fall back to "every column in the file" — if the model-input list isn't recorded
    # (older runs), show just the target rather than unrelated features.
    chans = [c for c in (meta.get("channels") or []) if c in sdf_full.columns]
    if not chans and not sdf_full.empty and (target in sdf_full.columns or "actual" in sdf_full.columns):
        chans = [target]

    df = df.copy()
    live_on = live_th is not None
    if live_on:
        df = sliding_apply_live(df, sdf_full, live_th)       # recompute m0..m5 live (consensus set below)

    method_cols = [c for c in ["is_anom_m0", "is_anom_m1", "is_anom_m2", "is_anom_m3", "is_anom_m4", "is_anom_m5"]
                   if c in df.columns]
    # ONE consensus = INTERSECTION of the methods chosen in "Consensus methods" (all present if none chosen)
    if live_on and live_th.get("cons_methods"):
        sel_methods = live_th["cons_methods"]
    elif cons is not None:
        sel_methods = cons["methods"]
    else:
        sel_methods = [c.replace("is_anom_", "") for c in method_cols]
    present = [m for m in sel_methods if f"is_anom_{m}" in df.columns]
    if present:
        votes = sum(df[f"is_anom_{m}"].astype(int) for m in present)
        df["is_anom_consensus"] = (votes >= len(present))     # len(present) = all must agree = intersection
    elif "is_anom_consensus" not in df.columns:
        df["is_anom_consensus"] = False

    flag_col = "is_anom_consensus" if sel_flag == "consensus" else f"is_anom_{sel_flag}"
    if flag_col not in df.columns:
        flag_col = method_cols[0] if method_cols else None

    cols = st.columns(1 + len(method_cols) + 1)
    cols[0].metric("Evaluated points", f"{len(df):,}")
    for i, c in enumerate(method_cols):
        cols[i + 1].metric(c.replace("is_anom_", "") + (" ✎" if live_on else ""), f"{int(df[c].sum()):,}")
    cols[-1].metric("consensus ∩ " + ",".join(present) if present else "consensus",
                    f"{int(df['is_anom_consensus'].sum()):,}",
                    help="intersection: bins flagged by ALL the selected consensus methods")

    view = ("Whole series (stream)" if not allow_windows else
            st.radio("View", ["Whole series (stream)", "Windows (context + horizon)"],
                     horizontal=True, key=key_prefix + "view"))
    if view.startswith("Whole"):
        show_all = len(chans) > 1 and st.checkbox("Show all model-input channels", value=True,
                                                  key=key_prefix + "allfeat")
        if show_all:
            st.caption(f"One row per **model-input channel** ({', '.join(chans)}). The red ○ anomalies are "
                       f"on the target (**{target}**) only; the other channels were fed "
                       f"to the multivariate model and are shown for reference (actual only).")
            show_scroll(sliding_features_plot(sdf_full, df, flag_col, chans, target, label))
        else:
            st.caption("Blue = actual (real series), red ○ = flagged by the selected method.")
            show_scroll(sliding_plot(df, flag_col, label))
    else:
        if sdf_full.empty or not meta.get("starts"):
            st.info("Per-window view needs sliding_series.csv + sliding_meta.json in the series folder — "
                    "re-run forecast_sliding_anomaly.py to generate them. Showing the whole-series stream instead.")
            show_scroll(sliding_plot(df, flag_col, label))
        else:
            starts = meta["starts"]
            n_win = len(starts)
            # st.slider needs min<max, so only show it when there is more than one window
            # (full mode and single-chunk series have exactly one — that used to crash the page here).
            if n_win <= 1:
                sel_win = 0
                st.caption("This representation has a **single window** for this series.")
            else:
                sel_win = st.slider("Window (context + horizon)", 0, n_win - 1, 0, key=key_prefix + "win")
            _C = meta.get("context") or meta.get("C_eff") or "?"
            _H = meta.get("horizon") or "?"
            st.caption(f"Window {sel_win} of {n_win - 1} — only this window is shown. "
                       f"**Grey band = context** (the past bins the model is given), **amber band = horizon** "
                       f"(the bins it forecasts — anomalies can only be flagged here). Blue = actual, red ○ = "
                       f"anomaly. Configured: context C = {_C}, horizon H = {_H} bins (the band can be shorter "
                       f"at the start/end of the series).")
            try:
                show_scroll(sliding_windows_plot(sdf_full, df, meta, flag_col, sel_win,
                                                 f"{label} · window {sel_win}/{len(starts)-1}"))
            except Exception as e:
                st.warning(f"Couldn't draw this window ({type(e).__name__}: {e}). "
                           f"Showing the whole-series stream instead.")
                show_scroll(sliding_plot(df, flag_col, label))

    # distribution of the anomaly score behind the highlighted method (or the normalized forecast error)
    with st.expander("📊 Anomaly-score distribution for this series", expanded=True):
        sname = f"score_{sel_flag}"
        if sname in df.columns and pd.to_numeric(df[sname], errors="coerce").notna().any():
            vals, lab = pd.to_numeric(df[sname], errors="coerce"), f"{sel_flag} score"
        elif {"truth", "pred"} <= set(df.columns):
            rng_ = float(df["truth"].max() - df["truth"].min()) or 1.0
            vals = (df["truth"] - df["pred"]).abs() / rng_
            lab = "normalized forecast error |actual − forecast| / range"
        else:
            vals, lab = None, None
        if vals is not None and flag_col in df.columns:
            fl = df[flag_col].to_numpy(dtype=bool)
            thr = float(vals[fl].min()) if fl.any() and vals[fl].notna().any() else None
            render_score_distribution(vals, fl, lab, thr=thr, thr_label="lowest flagged",
                                      title=f"Distribution of {lab} — highlight: {sel_flag}")
            st.caption("Red = bins flagged by the highlighted method, blue = the rest. "
                       + ("(consensus has no score of its own — the normalized forecast error is shown.)"
                          if sel_flag == "consensus" else ""))
        else:
            st.caption("No score column in this series' results.")

    # per-method count summary for this series (a one-line caption, not a score table)
    method_cols = [c for c in df.columns if c.startswith("is_anom_m")]
    if method_cols:
        summ = " · ".join(f"**{c.replace('is_anom_', '')}** {int(df[c].sum())}" for c in method_cols)
        if "is_anom_consensus" in df.columns:
            summ += f" · **consensus** {int(df['is_anom_consensus'].sum())}"
        live_tag = " (✎ recomputed live)" if live_on else ""
        st.caption(f"Anomalies per method over this series' {len(df)} evaluated points{live_tag} — {summ}")


@st.cache_data(show_spinner=False)
def sliding_rep_info(tag_dir):
    """Peek one series' meta in a representation folder to get its windowing + C/H + mode."""
    for f in sorted(glob.glob(os.path.join(tag_dir, "*", "*", "sliding_meta.json")))[:1]:
        try:
            m = json.load(open(f))
            return {"windowing": m.get("windowing", "causal"), "context": m.get("context"),
                    "horizon": m.get("horizon"), "mode": m.get("mode", ""), "data": m.get("data")}
        except Exception:
            pass
    return {"windowing": "causal", "context": None, "horizon": None, "mode": "", "data": None}


# windowing mode -> short human label for the UI
WIN_LABEL = {"causal": "causal (sliding)", "chunks": "chunks (no sliding)", "full": "full series (no sliding)"}


SLIDING_METHODS = ("m0", "m1", "m2", "m3", "m4", "m5")


def _read_flag_bits(path):
    """One series -> (uint8 per bin, bit i = is_anom_m{i}; bitmask of the methods present in the file).
    Reads ONLY the six flag columns (not the whole scores file)."""
    want = [f"is_anom_{m}" for m in SLIDING_METHODS]
    try:
        with open(path) as fh:
            hdr = fh.readline().strip().split(",")
        use = [c for c in want if c in hdr]
        if not use:
            return np.zeros(0, np.uint8), 0
        d = fast_read_csv(path, usecols=use)
    except Exception:
        return np.zeros(0, np.uint8), 0
    bits, present = np.zeros(len(d), np.uint8), 0
    for i, m in enumerate(SLIDING_METHODS):
        c = f"is_anom_{m}"
        if c in d.columns:
            bits |= _as_bool(d[c]).to_numpy(dtype=np.uint8) << i
            present |= 1 << i
    return bits, present


@st.cache_resource(show_spinner="Reading the anomaly flags of every series (first time only)…")
def sliding_flag_bits(base):
    """{(connection, target): (bits, present)} for every series of a representation. Read in parallel,
    once; also kept in <project>/.dashboard_cache so a restart doesn't re-read thousands of files
    (invalidated automatically when any scores file changes)."""
    import hashlib
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    lst = sliding_list(base)
    keys = [(str(r.connection), str(r.target)) for r in lst.itertuples(index=False)]
    paths = lst["path"].tolist()
    sig = []
    for pth in paths:
        try:
            sig.append(os.stat(pth).st_mtime_ns)
        except OSError:
            sig.append(0)
    sig = hashlib.md5(repr((paths, sig)).encode()).hexdigest()
    cache_f = os.path.join(PROJECT_ROOT, ".dashboard_cache",
                           "flags_" + hashlib.md5(os.path.abspath(base).encode()).hexdigest() + ".pkl")
    try:
        with open(cache_f, "rb") as fh:
            saved = pickle.load(fh)
        if saved.get("sig") == sig:
            return saved["bits"]
    except Exception:
        pass
    with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as ex:
        res = list(ex.map(_read_flag_bits, paths))
    out = dict(zip(keys, res))
    try:
        os.makedirs(os.path.dirname(cache_f), exist_ok=True)
        with open(cache_f, "wb") as fh:
            pickle.dump({"sig": sig, "bits": out}, fh)
    except Exception:
        pass                      # read-only project dir: just keep the in-memory cache
    return out


@st.cache_data(show_spinner=False)
def sliding_consensus_counts(base, methods):
    """Per series, the INTERSECTION consensus count = bins flagged by ALL the selected methods, read
    from each series' saved per-method flags. This is what makes the Overview's 'consensus' consistent
    with the metrics shown for a single series (the saved offline anom_consensus used a looser rule, so
    it could come out LARGER than the individual methods, which an intersection never can).
    Returns {(connection, target): count}. Cached per (base, methods)."""
    want = 0
    for m in methods:
        if m in SLIDING_METHODS:
            want |= 1 << SLIDING_METHODS.index(m)
    out = {}
    for k, (bits, present) in sliding_flag_bits(base).items():
        need = want & present            # only the selected methods this series actually has
        out[k] = int(((bits & need) == need).sum()) if need else 0
    return out


@st.cache_resource(show_spinner=False)
def conn_oui_map(paths):
    """conn_id -> OUI from the flow parquets used by the forecast representations (per-flow series)."""
    out = {}
    for pth in paths:
        if pth and os.path.exists(pth):
            mm = flow_meta_map(pth)
            if "oui" in getattr(mm, "columns", []):
                out.update({str(k): str(v) for k, v in mm["oui"].dropna().items()})
    return out


def series_oui(conn, omap):
    """Device maker of a forecast series: the OUI token in an oui-router series name, else the conn_id's
    OUI from the flow parquet; '' if unknown."""
    return oui_in_name(conn) or omap.get(str(conn), "")


def page_sliding():
    st.title("Forecasting · sliding-window forecast")
    st.caption("Forecast-based anomalies (forecast_sliding_anomaly.py). Windowing per run: "
               "**causal** = sliding overlapping context; **chunks** = disjoint long windows (no sliding); "
               "**full** = one window per series, context = whole series − horizon (no sliding). "
               "A point far from the forecast / outside its interval is flagged.")
    page_help("sliding")
    color_legend("forecast")
    runs_dir = DEF_SLIDING_RUNS
    reps = sliding_reps(runs_dir)
    if not reps:
        st.warning(NO_RUN_MSG); return

    # filter representations by windowing type (causal = sliding; chunks/full = the no-sliding experiments)
    rep_info = {tag: sliding_rep_info(d) for tag, d in reps}
    wins_present = sorted({rep_info[t]["windowing"] for t, _ in reps})
    win_order = [w for w in ("causal", "chunks", "full") if w in wins_present] + \
        [w for w in wins_present if w not in ("causal", "chunks", "full")]
    # open on DEFAULT_FORECAST_SERIES: the windowing / representation that contain it (causal preferred)
    _dc, _dt = DEFAULT_FORECAST_SERIES
    def_tags = sorted([t for t, d in reps if os.path.isfile(os.path.join(d, _dc, _dt, "sliding_scores.csv"))],
                      key=lambda t: (win_order.index(rep_info[t]["windowing"])
                                     if rep_info[t]["windowing"] in win_order else 99, t))
    _wdef = win_order.index(rep_info[def_tags[0]]["windowing"]) \
        if def_tags and rep_info[def_tags[0]]["windowing"] in win_order else 0
    if len(win_order) > 1:
        win_filter = st.sidebar.radio("Windowing", win_order, index=_wdef, horizontal=False,
                                      format_func=lambda w: WIN_LABEL.get(w, w),
                                      help="Each windowing is a separate experiment (different preprocessing of "
                                           "the series), so they are never mixed: pick one.")
    else:
        win_filter = win_order[0] if win_order else None
    if win_filter is not None:
        reps = [(t, d) for (t, d) in reps if rep_info[t]["windowing"] == win_filter]
    allowed_tags = {t for t, _ in reps}
    if not reps:
        st.warning("No representations for this windowing."); return
    # conn_id -> OUI (device maker) from the flow parquets these representations used
    _paths = tuple(dict.fromkeys([os.path.join(DATA_DIR, rep_info[t]["data"]) for t, _ in reps
                                  if rep_info[t].get("data")] + [DEF_FLOW_PARQUET]))
    omap = conn_oui_map(_paths)

    # which flag to highlight (shared by both modes)
    flag_opts = ["consensus", "m0", "m1", "m2", "m3", "m4", "m5"]
    sel_flag = st.sidebar.selectbox("Highlight", flag_opts, index=flag_opts.index("m5"))   # default: method 5
    anom_col = "anom_consensus" if sel_flag == "consensus" else f"anom_{sel_flag}"

    # flags shown are the ones the run saved (no in-app threshold retuning)
    live = None
    live_th = None
    cons = None
    method_opts = ["m0", "m1", "m2", "m3", "m4", "m5"]
    if sel_flag == "consensus":
        # retune the consensus from the SAVED per-method flags = intersection of the selected methods
        cons_methods = st.sidebar.multiselect("Consensus methods (intersection)", method_opts, default=method_opts,
                                              help="Consensus = flagged only where ALL selected methods agree.")
        cons = {"methods": cons_methods, "min": len(cons_methods)}   # len = intersection

    mode = st.sidebar.radio("Browse", ["By representation", "Compare one flow across representations"])

    # ---- Compare one flow across representations (same conn_id in flow_1min / flow_5min / ...) ----
    if mode.startswith("Compare"):
        idx = {k: {t: pth for t, pth in v.items() if t in allowed_tags} for k, v in sliding_index(runs_dir).items()}
        idx = {k: v for k, v in idx.items() if v}
        if not idx:
            st.warning("No series found."); return
        flows = sorted(idx.keys(), key=lambda k: (-len(idx[k]), k[0], k[1]))  # most-represented first
        st.sidebar.header("Flow")
        only_multi = st.sidebar.checkbox("Only flows present in ≥2 representations", value=True)
        view_flows = [k for k in flows if (not only_multi or len(idx[k]) >= 2)]
        if not view_flows:
            st.info("No flow is present in more than one representation yet. Re-run the other representations "
                    "(they share conn_ids) so the same flow can be compared here. Showing all flows for now.")
            view_flows = flows
        view_labels = [f"{c}  /  {t}"
                       + (f"  · {oui_vendor(series_oui(c, omap))}" if series_oui(c, omap) else "")
                       + f"   —  {len(idx[(c, t)])} rep: {', '.join(sorted(idx[(c, t)]))}"
                       for (c, t) in view_flows]
        sel = st.sidebar.selectbox("Pick a flow", view_labels)
        conn, tgt = view_flows[view_labels.index(sel)]
        reps_here = idx[(conn, tgt)]

        _o = series_oui(conn, omap)
        st.subheader(f"{conn}  ·  {tgt}" + (f"  ·  {oui_label(_o)}" if _o else ""))
        st.caption("Same flow, one block per representation — compare which points each binning (and its C/H) "
                   f"flags as anomalous. Highlight method: **{sel_flag}**.")
        chosen = st.multiselect("Representations to show", sorted(reps_here), default=sorted(reps_here))
        if not chosen:
            st.info("Select at least one representation."); return

        # compact side-by-side counts for the picked flow: m0..m5 + ONE consensus = intersection
        sel_methods = (live_th.get("cons_methods") if live_th else (cons["methods"] if cons else None)) \
            or ["m0", "m1", "m2", "m3", "m4", "m5"]
        crows = []
        for tag in sorted(reps_here):
            d = sliding_load_scores(reps_here[tag]).copy()
            m = sliding_load_meta(os.path.dirname(reps_here[tag]))
            if live_th is not None:
                d = sliding_apply_live(d, sliding_load_series(os.path.dirname(reps_here[tag])), live_th)
            row = {"representation": tag, "context C": m.get("context", ""), "horizon H": m.get("horizon", ""),
                   "win": m.get("windowing", "causal"), "eval_points": len(d)}
            for mm in ["m0", "m1", "m2", "m3", "m4", "m5"]:
                if f"is_anom_{mm}" in d.columns:
                    row[mm] = int(d[f"is_anom_{mm}"].sum())
            present = [mm for mm in sel_methods if f"is_anom_{mm}" in d.columns]
            if present:
                votes = sum(d[f"is_anom_{mm}"].astype(int) for mm in present)
                row["consensus"] = int((votes >= len(present)).sum())     # intersection
            crows.append(row)
        st.dataframe(pd.DataFrame(crows), use_container_width=True, hide_index=True)

        for tag in chosen:
            meta = sliding_load_meta(os.path.dirname(reps_here[tag]))
            ch = (f" · context {meta.get('context', '?')} · horizon {meta.get('horizon', '?')} · {meta.get('windowing', 'causal')}"
                  if meta else "")
            st.markdown(f"### `{tag}`{ch}")
            sliding_render_series(reps_here[tag], sel_flag, f"{tag}  ·  {conn} · {tgt} · highlight: {sel_flag}",
                                  key_prefix=f"cmp_{tag}_", allow_windows=True, live=live, cons=cons, live_th=live_th)
            st.divider()
        return

    # ---- By representation (default) ----
    def rep_fmt(tag):
        i = rep_info.get(tag, {})
        ch = f" · context {i.get('context')} · horizon {i.get('horizon')}" if i.get("context") else ""
        return f"{tag}  ·  {WIN_LABEL.get(i.get('windowing', 'causal'), i.get('windowing'))}{ch}"
    rep_tags = [r[0] for r in reps]
    _rdef = next((rep_tags.index(t) for t in def_tags if t in rep_tags), 0)
    rep_label = st.sidebar.selectbox("Representation", rep_tags, index=_rdef, format_func=rep_fmt,
                                     help="each run: windowing (causal=sliding, chunks/full=non-sliding) + C/H")
    base = dict(reps)[rep_label]
    _i = rep_info.get(rep_label, {})
    st.markdown(f"**Representation:** `{rep_label}`  ·  windowing: **{_i.get('windowing', 'causal')}**"
                + (f"  ·  context **{_i.get('context')}** bins · horizon **{_i.get('horizon')}** bins" if _i.get("context") else ""))
    lst = sliding_list(base)
    if lst.empty:
        st.warning("No series in this representation."); return
    summ = sliding_summary(base)

    # run-level overview (from summary files if present): per-method + consensus counts, plus protocol/ports
    if not summ.empty:
        st.markdown("#### Overview")
        over = summ.copy()
        # attach protocol + ports (per conn_id) from this representation's flow parquet, when it has them
        datafile = rep_info.get(rep_label, {}).get("data")
        if datafile:
            ppath = os.path.join(DATA_DIR, datafile)
            mmap = flow_meta_map(ppath) if os.path.exists(ppath) else pd.DataFrame()
            if not mmap.empty:
                over["connection"] = over["connection"].astype(str)
                over = over.merge(mmap, left_on="connection", right_index=True, how="left")
        # recompute the consensus column as the TRUE intersection of the selected methods (consistent
        # with the single-series metrics), replacing the saved offline value that could exceed the methods.
        over = over.loc[:, ~over.columns.duplicated()].copy()   # drop any duplicate column labels first
        over["connection"] = over["connection"].astype(str)
        sel_methods = (live_th.get("cons_methods") if live_th else (cons["methods"] if cons else None)) \
            or ["m0", "m1", "m2", "m3", "m4", "m5"]
        cc = sliding_consensus_counts(base, tuple(sel_methods))
        if "target" in over.columns:
            over["anom_consensus"] = [cc.get((str(r.connection), str(r.target)), 0)
                                      for r in over.itertuples(index=False)]
        count_cols = [c for c in over.columns if c.startswith("anom_")]
        over["oui"] = [series_oui(c, omap) for c in over["connection"]]
        over["vendor"] = over["oui"].map(oui_vendor)
        meta_cols = [c for c in ["oui", "vendor", "protocol", "src_port", "dst_port"] if c in over.columns]
        show_cols = [c for c in ["connection", "target", "n_bins", "n_windows", "n_eval"] if c in over.columns] \
            + meta_cols + count_cols
        ren = {c: ("consensus" if c == "anom_consensus" else c.replace("anom_", "")) for c in count_cols}
        disp = over[show_cols].rename(columns=ren)
        disp = disp.loc[:, ~disp.columns.duplicated()]        # never leave duplicate labels for sort_values
        renamed = [ren[c] for c in count_cols if ren[c] in disp.columns]
        sort_c = "consensus" if "consensus" in disp.columns else (
            renamed[-1] if renamed else ("connection" if "connection" in disp.columns else disp.columns[0]))
        st.dataframe(disp.sort_values(sort_c, ascending=False), use_container_width=True, height=280)
        st.caption(f"Per-method counts (m0–m5) are the saved offline values. **consensus** is recomputed here "
                   f"as the intersection of {', '.join(sel_methods)} (bins all of them agree on), so it is always "
                   f"≤ each method. OUI/vendor and protocol/ports are looked up per conn_id from the flow parquet.")

    # rank the series for the picker by the selected flag's count (from summary), else alphabetical
    lst = lst.copy()
    if not summ.empty:
        key = None
        for c in summ.columns:
            if c == anom_col or (sel_flag == "consensus" and c.startswith("anom_consensus")):
                key = c; break
        if key:
            m = summ.set_index(["connection", "target"])[key].to_dict()
            lst["rank"] = [m.get((r.connection, r.target), -1) for r in lst.itertuples(index=False)]
            lst = lst.sort_values("rank", ascending=False)

    # ---- router + series selection ON THE MAIN PAGE (not the sidebar) ----
    lst["router"] = lst["connection"].astype(str).str.split("_", n=1).str[0]   # router = conn_id prefix
    lst["oui"] = [series_oui(c, omap) for c in lst["connection"]]
    lst["_group"] = [oui_label(o) if o else "(device maker unknown)" for o in lst["oui"]]
    routers = ["All"] + sorted(lst["router"].unique())
    st.markdown("#### Select a series")
    scols = st.columns([1, 1.4, 2])
    sel_router = scols[0].selectbox("Router", routers, help="show only flows from one router (conn_id prefix)")
    if sel_router != "All":
        lst = lst[lst["router"] == sel_router]
    sel_group = scols[1].selectbox("Device maker (OUI · vendor)", ["All"] + sorted(lst["_group"].unique()),
                                   help="Device maker = the OUI (first 3 bytes of the MAC) with its vendor name — "
                                        "from the series name (oui×router) or the flow parquet (per-flow series).")
    if sel_group != "All":
        lst = lst[lst["_group"] == sel_group]
    if lst.empty:
        st.info("No series for this router / device maker."); return
    labels = [f"{r.connection}  /  {r.target}"
              + (f"  · {oui_vendor(r.oui)}" if r.oui else "")
              + (f"   [{int(r.rank)}]" if "rank" in lst.columns and r.rank >= 0 else "")
              for r in lst.itertuples(index=False)]
    _hit = np.flatnonzero(((lst["connection"].astype(str) == _dc) & (lst["target"].astype(str) == _dt)).to_numpy())
    sel = scols[2].selectbox("Series", labels, index=int(_hit[0]) if len(_hit) else 0)   # default series
    row = lst.iloc[labels.index(sel)]

    # when a router is selected, list its flows (+ saved anomaly counts) in a table
    if sel_router != "All":
        rtab = add_vendor_col(lst[["connection", "target", "oui"]].copy())
        if not summ.empty:
            rtab = rtab.merge(summ, on=["connection", "target"], how="left")
        rtab = rtab.loc[:, ~rtab.columns.duplicated()]
        ccols = [c for c in rtab.columns if c.startswith("anom_")]
        keep = ["connection", "target", "oui", "vendor"] + [c for c in ["n_bins", "n_windows", "n_eval"]
                                                            if c in rtab.columns] + ccols
        rren = {c: ("consensus" if c == "anom_consensus" else c.replace("anom_", "")) for c in ccols}
        rtab = rtab[keep].rename(columns=rren)
        rtab = rtab.loc[:, ~rtab.columns.duplicated()]
        with st.expander(f"Flows on router `{sel_router}` ({len(lst)}) — saved per-method anomaly counts"):
            st.dataframe(rtab, use_container_width=True, height=240)

    st.subheader(f"{row['connection']}  ·  {row['target']}" + (f"  ·  {oui_label(row['oui'])}" if row["oui"] else ""))
    sliding_render_series(row["path"], sel_flag,
                          f"{row['connection']} · {row['target']} · highlight: {sel_flag}",
                          key_prefix="single_", allow_windows=True, live=live, cons=cons, live_th=live_th)


# ============================================================================
# Dispatch
# ============================================================================
st.sidebar.title("Anomaly dashboards")
# build + runtime versions: if you don't see THIS date, the running app is still on old code (wrong
# path / wrong env / browser cache). The zoom toolbar needs Streamlit >= 1.36 for chart `config`.
try:
    import plotly as _pl
    _plv = _pl.__version__
except Exception:
    _plv = "?"
st.sidebar.caption(f"build {BUILD_TAG} · streamlit {st.__version__} · plotly {_plv}")
if tuple(int(x) for x in (st.__version__.split(".") + ["0", "0"])[:2]) < (1, 36):
    st.sidebar.warning("Your Streamlit is older than 1.36 — the chart zoom toolbar can't be configured. "
                       "Run the app from the uv venv (newer Streamlit), not the base conda env.")
# ---- experiments, grouped by the QUESTION each one answers (family -> method) ----
FAMILIES = {
    "① Connections (flows)": {
        "q": "Is one connection unusual? Compare it with normal connections.",
        "methods": {
            "KL — distribution distance": (page_kl, "How different its traffic is from the normal baseline."),
            "KDE — density": (page_kde, "How far it sits from the crowd of normal connections."),
            "KL per device maker (OUI)": (page_kl_split, "KL computed separately for each device maker and data split."),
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
FLOW_COMPARE_PAGES = {page_kl, page_kde, page_kl_split}


def _nav_radio(label, options, captions, key):
    try:
        return st.sidebar.radio(label, options, captions=captions, key=key)
    except TypeError:                       # Streamlit without radio captions
        return st.sidebar.radio(label, options, key=key)


family = _nav_radio("What do you want to look at?", list(FAMILIES), [f["q"] for f in FAMILIES.values()],
                    key="nav_family")
_methods = FAMILIES[family]["methods"]
if len(_methods) > 1:
    method = _nav_radio("Method", list(_methods), [d for _, d in _methods.values()],
                        key="nav_method_" + re.sub(r"\W+", "_", family))
else:
    method = next(iter(_methods))
    st.sidebar.caption(f"Method: **{method}** — {_methods[method][1]}")
page_fn = _methods[method][0]

with st.sidebar.expander("ℹ️ About this dashboard", expanded=False):
    st.markdown(
        "This app looks for **unusual network traffic** on home routers. The pages are grouped by the "
        "**question** they answer; each page has its own *How to read this page* panel at the top.\n\n"
        "**① Connections (flows)** — one connection at a time. Three detectors, three identical pages: table of "
        "possible anomalies → pick one → compare it with its closest normal flows → see where its score sits in "
        "the distribution.\n"
        "- *KL* — how different its traffic distribution is from the normal baseline.\n"
        "- *KDE* — how far it sits from the crowd (density).\n"
        "- *KL per device maker* — KL computed separately for each device maker and split.\n\n"
        "**② Device-maker traffic (windows)** — one router × device maker × direction series, cut into time "
        "windows; shows the windows flagged by KDE (odd moment), KL (lasting change) or both (default).\n\n"
        "**③ Forecasting** — a model predicts each bin from its past (*context*) over the next bins (*horizon*); "
        "bins far from the prediction are flagged.\n\n"
        "**Device maker** = the OUI (first 3 bytes of a MAC address), shown with its **vendor name** "
        + ("from the IEEE registry (netaddr)" if _HAVE_NETADDR else
           "— *install `netaddr` (`uv pip install netaddr`) to get vendor names from the IEEE registry*")
        + (" + a local overrides list" if os.path.exists(OUI_VENDOR_CSV) else "")
        + ". *randomized MAC* = a privacy MAC with no vendor.\n\n"
        "Colours everywhere: **red = possible anomaly**, **blue = normal / actual**; in forecast windows "
        "**grey = context**, **amber = horizon**.")
# ---- user documentation (PDF next to this script; the button hides itself if the file is missing) ----
DOC_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_documentation.pdf")


@st.cache_resource(show_spinner=False)
def _doc_bytes(path, mtime):
    with open(path, "rb") as fh:
        return fh.read()


if os.path.exists(DOC_PDF):
    st.sidebar.download_button("📄 Download documentation", data=_doc_bytes(DOC_PDF, os.path.getmtime(DOC_PDF)),
                               file_name="dashboard_documentation.pdf", mime="application/pdf",
                               use_container_width=True,
                               help="The user guide: every page, control, colour and default of this app (PDF).")
# ---- automatic updates (pipeline.py): when it finishes it touches <project>/.pipeline_stamp; every
#      cached table is then dropped once, so all pages show the new data and the new runs ----
PIPELINE_STAMP = os.path.join(PROJECT_ROOT, ".pipeline_stamp")


@st.cache_resource(show_spinner=False)
def _stamp_seen():
    return {"mtime": None}


def pipeline_info():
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


_pinfo = pipeline_info()
if _pinfo and _pinfo.get("updated"):
    try:
        _upd = pd.Timestamp(_pinfo["updated"]).strftime("%d %b %Y, %H:%M")
    except Exception:
        _upd = str(_pinfo["updated"])
    st.sidebar.caption(f"🔄 Data updated automatically · last update **{_upd}**",
                       help="New router logs are downloaded and the analyses re-run by the pipeline; "
                            "each page shows its newest saved analysis first.")
if not _HAVE_NETADDR:
    st.sidebar.caption("ℹ️ Vendor names need `netaddr` — `uv pip install netaddr` (offline IEEE registry).")

# ---- global chart controls (apply to every chart) ----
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

# (3) preload the flow parquets once (cached), so the first flow page doesn't wait for the big read.
#     After the cache is warm this is instant; the spinner shows only on the first cold start.
_preload = [p for p in dict.fromkeys([DEF_FLOW_PARQUET, FLOW_PARQUET_BY_BIN.get("1min"),
                                      FLOW_PARQUET_BY_BIN.get("5min")]) if p and os.path.exists(p)]
if _preload:
    with st.spinner("Preloading flow data… (first start only)"):
        for _pq in _preload:
            try:
                load_flow_parquet(_pq)      # shared in-memory table (instant on every later rerun)
                flow_row_index(_pq)         # conn_id -> rows, so picking a flow is a slice lookup
                flow_meta_map(_pq)          # conn_id -> protocol/ports/OUI (flow tables, forecast vendors)
            except Exception:
                pass

st.sidebar.divider()
page_fn()