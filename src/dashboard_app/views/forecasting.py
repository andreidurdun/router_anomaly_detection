"""③ Forecasting: sliding-window forecast anomalies from forecast_sliding_anomaly.py
(results/sliding/<representation>/<connection>/<target>/...)."""
import glob
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..charts import fragment, render_score_distribution, show_scroll
from ..data import fast_read_csv, flow_meta_map
from ..help_texts import color_legend, page_help
from ..settings import (DATA_DIR, DEF_FLOW_PARQUET, DEF_SLIDING_RUNS, DEFAULT_FORECAST_SERIES, NO_RUN_MSG,
                        PROJECT_ROOT)
from ..theme import CTX_LEG, FONT, HZ_LEG, TH
from ..vendors import add_vendor_col, oui_in_name, oui_label, oui_vendor

# WebGL scatter: renders the FULL series (no downsampling) far faster in the browser than SVG.
# Used for the forecast plots (few subplots each, well under the browser's WebGL-context limit).
GL = go.Scattergl


# ----------------------------------------------------------------------------
# Results of a forecasting run
# ----------------------------------------------------------------------------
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


def _bool_col(v):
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
            df[c] = _bool_col(df[c])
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
        fig.add_vrect(x0=t[c0], x1=t[h0], fillcolor=TH["ctx_fill"], line_width=0, layer="below")
        fig.add_annotation(x=t[c0], y=1, xref="x", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                           text=f"<b>CONTEXT</b> · {n_ctx} bins", font=dict(size=11, color=TH["fg"]),
                           bgcolor="rgba(0,0,0,0)")
    fig.add_vrect(x0=t[h0], x1=t_end, fillcolor=TH["hz_fill"], line_width=0, layer="below")
    fig.add_annotation(x=t[h0], y=1, xref="x", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                       text=f" <b>HORIZON</b> · {n_hz} bins", font=dict(size=11, color=TH["fg"]))
    fig.add_shape(type="line", x0=t[h0], x1=t[h0], y0=0, y1=1, xref="x", yref="paper",
                  line=dict(color=TH["hz_edge"], width=1.5))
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


@fragment
def sliding_render_series(scores_path, sel_flag, label, key_prefix="", allow_windows=True, cons=None):
    """Metrics row + whole-series/windows plot for ONE series. Reused by both the
    single-representation view and the per-flow cross-representation comparison.
    cons = {"methods": [...]}: the consensus is the intersection of these methods (default: all)."""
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

    method_cols = [c for c in ["is_anom_m0", "is_anom_m1", "is_anom_m2", "is_anom_m3", "is_anom_m4", "is_anom_m5"]
                   if c in df.columns]
    # ONE consensus = INTERSECTION of the methods chosen in "Consensus methods" (all present if none chosen)
    if cons is not None:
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
        cols[i + 1].metric(c.replace("is_anom_", ""), f"{int(df[c].sum()):,}")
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
        st.caption(f"Anomalies per method over this series' {len(df)} evaluated points — {summ}")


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
            bits |= _bool_col(d[c]).to_numpy(dtype=np.uint8) << i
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
    cons = None
    method_opts = ["m0", "m1", "m2", "m3", "m4", "m5"]
    if sel_flag == "consensus":
        # retune the consensus from the SAVED per-method flags = intersection of the selected methods
        cons_methods = st.sidebar.multiselect("Consensus methods (intersection)", method_opts, default=method_opts,
                                              help="Consensus = flagged only where ALL selected methods agree.")
        cons = {"methods": cons_methods}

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
        sel_methods = (cons["methods"] if cons else None) or list(SLIDING_METHODS)
        crows = []
        for tag in sorted(reps_here):
            d = sliding_load_scores(reps_here[tag]).copy()
            m = sliding_load_meta(os.path.dirname(reps_here[tag]))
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
                                  key_prefix=f"cmp_{tag}_", allow_windows=True, cons=cons)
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
        sel_methods = (cons["methods"] if cons else None) or list(SLIDING_METHODS)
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
                          key_prefix="single_", allow_windows=True, cons=cons)
