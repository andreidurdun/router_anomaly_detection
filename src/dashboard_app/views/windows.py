"""② Device-maker traffic (windows): per-series window anomalies from oui_router_anomaly.py."""
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..charts import render_score_distribution, show, show_scroll, sync_x
from ..data import as_bool, map_unique, resolve_parquet
from ..help_texts import color_legend, page_help
from ..runs import pick_run
from ..settings import DATA_DIR, DEF_OUI_RUNS, DEF_WINDOWS_PARQUET, DEFAULT_WIN_CHANNELS, NO_RUN_MSG
from ..theme import FONT, HILITE_EDGE, HILITE_FILL, HILITE_LINE, TH
from ..vendors import oui_label


# ----------------------------------------------------------------------------
# Results of a device-maker windows run
# ----------------------------------------------------------------------------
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
            df[c] = df[c].map(as_bool).astype(bool)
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


# ----------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------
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
