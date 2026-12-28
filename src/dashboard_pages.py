"""dashboard_pages.py — the dashboard's pages (dashboard.py runs main() from here).

* ① Connections (flows): KL, KDE, KL per device maker (OUI) (results/anomaly_kl_oui/<run>/split*/
  scores_all.csv), KDE per device maker — same layout, shared helpers.
* ② Device-maker traffic (windows): per-series window anomalies from oui_router_anomaly.py.
* ③ Forecasting: sliding-window forecast anomalies from forecast_sliding_anomaly.py
  (results/sliding/<representation>/<connection>/<target>/...).
* ④ Data: what the analyses read — the newest data profile written by src/tools/data_profile.py
  (results/profile/<date_time>/: summary.json, tables/*.csv, png/*.png, report.html). Read-only: the
  page only shows the saved profile; making one is a server command.
* The app frame (at the end): page setup, sidebar (navigation, documentation, update notice, chart
  controls) and the dispatch to the selected page. main() runs on every Streamlit rerun.
"""
import glob
import io
import json
import math
import os
import re
import zipfile

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard_base import (add_vendor_col, as_bool, BUILD_TAG, color_legend, config_channels, CTX_LEG, DATA_DIR,
                            DEF_FLOW_PARQUET, DEF_KDE_OUI_RUNS, DEF_KDE_RUNS, DEF_KL_RUNS, DEF_OUI_RUNS,
                            DEF_PROFILE_RUNS, DEF_SLIDING_RUNS, DEF_SPLIT_RUNS, DEF_WINDOWS_PARQUET,
                            DEFAULT_FORECAST_SERIES, DEFAULT_N_NORMALS, DEFAULT_PICK, DEFAULT_WIN_CHANNELS,
                            DOC_PDF, fast_read_csv, flag_mask, flow_features_help, flow_meta_map, fmt_dur, FONT,
                            fragment, get_flow_frames, HAVE_NETADDR, HILITE_EDGE, HILITE_FILL, HILITE_LINE,
                            HZ_LEG, map_unique, NO_RUN_MSG, oui_in_name, oui_label, oui_vendor, OUI_VENDOR_CSV,
                            page_help, pick_run, PIPELINE_STAMP, pretty, PROJECT_ROOT, read_config,
                            read_csv_cached, read_parquet_rows, REGION_HELP, render_score_distribution,
                            resolve_flow_parquet, resolve_parquet, run_rule_default, show, show_scroll,
                            split_load_scores, sync_x, TH, theme_picker)


# ==================================================================================================
# ① Connections (flows): the KL, KDE and KL / KDE per device maker (OUI) pages
# ==================================================================================================
# ----------------------------------------------------------------------------
# Plots: one flow alone, or a possible anomaly next to its normal flows
# ----------------------------------------------------------------------------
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
    dur = fmt_dur(flow["index"][-1] - flow["index"][0]) if len(flow["index"]) else "?"
    fig.update_layout(height=260 * nrows + 60, margin=dict(l=40, r=20, t=50, b=30),
                      paper_bgcolor=TH["bg"], plot_bgcolor=TH["bg"], font=FONT, hovermode="x unified",
                      title=dict(text=f"{t['tag']} | {flow['protocol']} {flow['src_port']}→{flow['dst_port']} "
                                      f"| ⏱ {dur} | score={t['d']:.3g}", font=dict(size=13, color=TH["fg"])))
    return sync_x(fig)          # zoom one channel -> every channel of this flow follows


# ----------------------------------------------------------------------------
# Results of a KL / KDE run
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# The page building blocks shared by KL, KDE and KL per device maker
# ----------------------------------------------------------------------------
FLOW_TABLE_COLS = ["region_id", "length_group", "router", "oui", "vendor", "split", "service", "protocol", "src_port", "dst_port",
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
        mm = flow_meta_map(parquet, tuple(d["conn_id"].unique()))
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
    out = (a["conn_id"].str[:28] + " | " + score_label + "=" + sv.map(lambda v: f"{v:.3g}").astype(str) + " | " + vend.astype(str)
           + " | " + col("protocol") + " " + col("src_port") + "→" + col("dst_port") + " " + col("service"))
    return out.str.rstrip()


def flow_page_metrics(all_df, adf):
    """The same four headline numbers on every flow page."""
    c = st.columns(4)
    # distinct flows (KL per device maker lists a flow once per split)
    c[0].metric("Flows analysed", f"{all_df['conn_id'].nunique() if 'conn_id' in all_df.columns else len(all_df):,}")
    c[1].metric("Possible anomalies", f"{len(adf):,}")
    n_reg = int(adf.loc[pd.to_numeric(adf.get("region_id", pd.Series(-1, index=adf.index)),
                                      errors="coerce").fillna(-1) >= 0, "region_id"].nunique()) \
        if "region_id" in adf.columns else 0
    c[2].metric("Groups of similar flows", f"{n_reg:,}")
    c[3].metric("Device makers flagged", f"{adf['oui'].nunique():,}" if "oui" in adf.columns else "—")
    if adf.empty:
        st.info("No flow was flagged as a possible anomaly in this analysis.")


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
        dur_a = fmt_dur(frames[a_cid]["index"][-1] - frames[a_cid]["index"][0])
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
        if "D_i" in all_df.columns and "sig_anomaly" in all_df.columns:
            # KL without anomalous_flows.csv (no significant region): flagged = in a significant region only
            all_df["_flag"] = map_unique(all_df["sig_anomaly"], as_bool).astype(bool).to_numpy()
        adf = all_df[all_df["_flag"]].copy()
    # make sure the score + device maker are on the anomaly rows (anomalous_flows.csv may lack them)
    for col in (score_col, "oui", "region_id", "length_group"):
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


# ----------------------------------------------------------------------------
# The pages
# ----------------------------------------------------------------------------
def page_flow_experiment(title, subtitle, default_runs, score_col, score_label, nearest_kind, page_key=None,
                         help_key=None):
    page_key = page_key or nearest_kind
    st.title(title)
    st.caption(subtitle)
    page_help(help_key or ("kl_flows" if nearest_kind == "kl" else "kde_flows"))
    color_legend("flows")
    run = pick_run(default_runs, page_key)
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
    lgroups = cfg.get("length_groups") or []
    if lgroups:
        st.caption("Flows of similar duration were analysed separately, each against its own baseline: "
                   + "; ".join(f"**{g.get('label')}** {int(g.get('n_flows') or 0):,} flows" for g in lgroups)
                   + ". The **length_group** column shows each flow's group.")
    if cfg.get("split_type") == "random":
        st.caption(f"No filter: the flows were split at random into **{cfg.get('n_splits') or 5} parts**; each part "
                   "was compared once with the other parts, so every flow was scored once. The **split** column "
                   "shows each flow's part.")
    if cfg.get("exclude_ports"):
        st.caption("Flows on port " + ", ".join(str(p) for p in cfg["exclude_ports"])
                   + " (HTTPS / QUIC) were left out of this analysis.")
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

    def scope_len(row):
        m = all_df["length_group"].astype(str) == str(row.get("length_group"))
        return all_df.loc[m, score_col], all_df.loc[m, "_flag"]

    def scope_cols(cols):
        def fn(row):
            m = pd.Series(True, index=all_df.index)
            for c in cols:
                m &= all_df[c].astype(str) == str(row.get(c))
            return all_df.loc[m, score_col], all_df.loc[m, "_flag"]
        return fn

    def _has(c):
        return c in all_df.columns and c in adf.columns

    scopes, first_help = {}, ""
    # first: the pool the flow's score was computed in (scores are comparable only within it)
    if _has("oui_group"):                          # KDE per device maker
        cols = ["oui_group"] + (["length_group"] if _has("length_group") else [])
        name = "same device maker" + (" · length group" if len(cols) > 1 else "")
        scopes[name] = scope_cols(cols)
        first_help = (f"**{name}** — only the flows this flow's density was computed against (the fairest "
                      "comparison).  \n")
    elif _has("split"):                             # KL with random splits
        cols = (["length_group"] if _has("length_group") else []) + ["split"]
        name = ("same length group · split" if len(cols) > 1 else "same split")
        scopes[name] = scope_cols(cols)
        first_help = (f"**{name}** — only the flows scored together with the selected flow, against the same "
                      "baseline (the fairest comparison).  \n")
    if _has("length_group") and not _has("oui_group"):
        scopes["same length group"] = scope_len
        if not first_help:
            first_help = ("**same length group** — only flows of similar duration, analysed together with the "
                          "selected flow (the fairest comparison).  \n")
    scopes["all flows in this run"] = scope_all
    if "oui" in all_df.columns and "same device maker" not in scopes:
        scopes["same device maker (OUI)"] = scope_oui
    flow_compare_section(
        adf=adf, all_df=all_df, score_col=score_col, score_label=score_label,
        group_label="Device maker (OUI · vendor)", normals_fn=normals_fn,
        normals_note=("nearest normal flows saved by the run" if nearest_kind == "kde"
                      else "nearest reference flows of its region, saved by the run"),
        dist_scopes=scopes, flow_parquet=flow_parquet, bin_freq=bin_freq,
        all_ch=config_channels(cfg, ("packet_count",)), key=f"{page_key}_",
        default_id=run_rule_default(run, page_key) or DEFAULT_PICK.get(page_key),
        dist_help=(first_help
                   + ("**same length group** — only flows of similar duration.  \n"
                      if "same length group" in scopes and not first_help.startswith("**same length group**")
                      else "")
                   + "**all flows in this run** — every scored flow.  \n"
                   "**same device maker (OUI)** — only flows of the same device maker as the selected flow."))


def page_kl():
    page_flow_experiment(
        "Flows · KL — distribution distance",
        "Whole connections whose behaviour differs most from the normal baseline (anomaly_kl.py). "
        "Pick a possible anomaly to compare it against its closest normal flows.",
        DEF_KL_RUNS, "D_i", "D_i", nearest_kind="kl")


def page_kde():
    page_flow_experiment(
        "Flows · KDE — density",
        "Whole connections that sit far from the bulk of normal traffic (kde_anomaly.py). "
        "Pick a possible anomaly to compare it against its closest normal flows.",
        DEF_KDE_RUNS, "neg_log_density", "−log density", nearest_kind="kde")


def page_kde_oui():
    page_flow_experiment(
        "Flows · KDE per device maker (OUI)",
        "Whole connections that sit far from the other connections of the same device maker (kde_anomaly.py "
        "--per-oui). Pick a possible anomaly to compare it against its closest normal flows.",
        DEF_KDE_OUI_RUNS, "neg_log_density", "−log density", nearest_kind="kde", page_key="kdeoui",
        help_key="kde_oui")


# ==================================================================================================
# ① Connections (flows): KL per device maker (OUI) — results/anomaly_kl_oui/<run>/split*/scores_all.csv
# ==================================================================================================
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
                                 as_bool).astype(bool)
    _ol = map_unique(all_df["oui"], oui_label) if "oui" in all_df.columns else pd.Series("", index=all_df.index)
    _lg = (" · " + all_df["length_group"].astype(str)) if "length_group" in all_df.columns else ""
    all_df["_group"] = _ol + " (" + all_df["split"].astype(str) + _lg + ")"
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
    # runs that record their settings (run_config.json) use their own data file and bin; older runs: 1-minute data
    cfg = read_config(run)
    bin_freq = str(cfg.get("bin") or "1min")
    flow_parquet = resolve_parquet(DATA_DIR, resolve_flow_parquet(cfg) if cfg else DEF_FLOW_PARQUET,
                                   patterns=["new_data_aggregated_*.parquet"])

    scores = split_load_scores(run)
    if scores.empty:
        st.warning("No split*/scores_all.csv in this run."); return
    if "sig_anomaly" not in scores.columns:
        st.warning("scores_all.csv has no sig_anomaly column — unexpected format."); return
    all_df, adf = kloui_page_data(run, flow_parquet)
    if all_df is None:
        st.warning("scores_all.csv has no cid column."); return

    flow_page_metrics(all_df, adf)
    lgroups = cfg.get("length_groups") or []
    if lgroups:
        st.caption("Flows of similar duration were analysed separately, each against its own baseline: "
                   + "; ".join(f"**{g.get('label')}** {int(g.get('n_flows') or 0):,} flows" for g in lgroups)
                   + ". The **length_group** column shows each flow's group.")
    if cfg.get("exclude_ports"):
        st.caption("Flows on port " + ", ".join(str(p) for p in cfg["exclude_ports"])
                   + " (HTTPS / QUIC) were left out of this analysis.")
    flow_anomaly_table(adf)

    # channels: union over the splits' summary.txt (each split records the channels it used)
    all_ch = []
    for sp in sorted(all_df["split"].dropna().unique()):
        for ch in split_read_summary(run, sp)[0]:
            if ch not in all_ch:
                all_ch.append(ch)

    has_lg = "length_group" in all_df.columns

    def _same(row):
        """The pool the flow was scored in: same device maker + split (+ length group)."""
        m = (all_df["oui"].astype(str) == str(row.get("oui"))) & (all_df["split"] == row["split"])
        if has_lg:
            m &= all_df["length_group"].astype(str) == str(row.get("length_group"))
        return m

    def normals_fn(row):
        """Reference normals of the SAME device maker + split (+ length group), closest to the threshold first."""
        m = _same(row) & (~all_df["_flag"])
        if "set" in all_df.columns:
            m &= all_df["set"].astype(str) == "A"
        return all_df[m].sort_values("D_i", ascending=False)["conn_id"].tolist()

    def scope_group(row):
        m = _same(row)
        return all_df.loc[m, "D_i"], all_df.loc[m, "_flag"]

    def scope_split(row):
        m = all_df["split"] == row["split"]
        return all_df.loc[m, "D_i"], all_df.loc[m, "_flag"]

    def scope_all(row):
        return all_df["D_i"], all_df["_flag"]

    flow_compare_section(
        adf=adf, all_df=all_df, score_col="D_i", score_label="D_i",
        group_label="Device maker (OUI · vendor) · split" + (" · length group" if has_lg else ""), normals_fn=normals_fn,
        normals_note="normal flows of the same device maker and split" + (" and length group" if has_lg else "")
                     + ", closest to the threshold first",
        dist_scopes={"same device maker · split" + (" · length group" if has_lg else ""): scope_group,
                     "whole split": scope_split, "all flows in this run": scope_all},
        flow_parquet=flow_parquet, bin_freq=bin_freq, all_ch=all_ch or config_channels(cfg, ("packet_count",)),
        key="kloui_",
        default_id=DEFAULT_PICK.get("kloui"),
        dist_help=(("**same device maker · split · length group** — only the flows of this OUI in this split and "
                    "length group" if has_lg else
                    "**same device maker · split** — only the flows of this OUI in this split")
                   + ": the group whose baseline the flow's D_i was computed against (the fairest comparison).  \n"
                   "**whole split** — every device maker in this split: how the flow ranks among all flows of that "
                   "split.  \n"
                   "**all flows in this run** — every split together; the splits have different baselines and "
                   "thresholds, so use it only as overall context."))


# ==================================================================================================
# ② Device-maker traffic (windows): per-series window anomalies from oui_router_anomaly.py
# ==================================================================================================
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
    wdf = read_parquet_rows(windows_path, cols, "window_id", wanted)   # never the whole file in memory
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


# ==================================================================================================
# ③ Forecasting: sliding-window forecast anomalies from forecast_sliding_anomaly.py (results/sliding/<representation>/<connection>/<target>/...)
# ==================================================================================================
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
def conn_oui_map(paths, conns):
    """conn_id -> OUI of the given forecast series, from the flow parquets used by the representations."""
    out = {}
    for pth in paths:
        if pth and os.path.exists(pth):
            mm = flow_meta_map(pth, conns)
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
    _conns = tuple(sorted({str(c) for _, d in reps for c in sliding_list(d)["connection"]}))
    omap = conn_oui_map(_paths, _conns)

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
            mmap = (flow_meta_map(ppath, tuple(sorted(set(summ["connection"].astype(str)))))
                    if os.path.exists(ppath) and "connection" in summ.columns else pd.DataFrame())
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


# ==================================================================================================
# ④ Data: what the analyses read — the newest data profile written by src/tools/data_profile.py (read-only)
# ==================================================================================================
LG_LABELS = ["< 30 min", "30 min - 2 h", "2 - 8 h", "8 - 24 h", ">= 24 h"]
FLOW_FILES = {"flows5": "5-minute flows", "flows60": "1-minute flows"}
FLOW_SECTIONS = ["Flow lengths", "Lengths by bin size", "Columns & channels", "Time coverage", "Routers",
                 "Device makers", "Protocols & ports", "Without HTTP / QUIC"]
NO_PROFILE_MSG = ("No data profile has been made yet. On the server, from the project folder: "
                  "`python src/tools/data_profile.py` (about 15–30 min; the page shows it when it is done).")


# --------------------------------------------------------------------------- #
# Saved profiles                                                               #
# --------------------------------------------------------------------------- #
def _profiles_key():
    try:
        return tuple(sorted((d.name, d.stat().st_mtime) for d in os.scandir(DEF_PROFILE_RUNS) if d.is_dir()))
    except OSError:
        return ()


@st.cache_data(show_spinner=False)
def list_profiles(_key):
    """(folder name, readable label) of every finished profile (has summary.json), newest first."""
    out = []
    for name, mt in _key:
        if not os.path.exists(os.path.join(DEF_PROFILE_RUNS, name, "summary.json")):
            continue
        t = pd.to_datetime(name[:15], format="%Y-%m-%d_%H%M", errors="coerce")
        if pd.isna(t):
            t = pd.Timestamp(mt, unit="s")
        out.append((t, name))
    out.sort(reverse=True)
    return [(n, t.strftime("%d %b %Y, %H:%M")) for t, n in out]


@st.cache_data(show_spinner=False)
def _summary(name, _mt):
    try:
        with open(os.path.join(DEF_PROFILE_RUNS, name, "summary.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False)
def _table(name, table, _mt):
    p = os.path.join(DEF_PROFILE_RUNS, name, "tables", table + ".csv")
    try:
        return pd.read_csv(p)
    except Exception:
        return None


@st.cache_resource(show_spinner="Packing the report…")
def _report_zip(name, _mt):
    root = os.path.join(DEF_PROFILE_RUNS, name)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d, _sub, files in os.walk(root):
            for f in files:
                p = os.path.join(d, f)
                z.write(p, os.path.join("data_profile_" + name, os.path.relpath(p, root)))
    return buf.getvalue()


class Profile:
    def __init__(self, name):
        self.name = name
        self.root = os.path.join(DEF_PROFILE_RUNS, name)
        try:
            self.mt = os.path.getmtime(os.path.join(self.root, "summary.json"))
        except OSError:
            self.mt = 0
        self.summary = _summary(name, self.mt)

    def table(self, t):
        return _table(self.name, t, self.mt)

    def img(self, png, caption=None):
        p = os.path.join(self.root, "png", png + ".png")
        if not os.path.exists(p):
            return False
        try:
            st.image(p, caption=caption, width="stretch")
        except Exception:
            st.image(p, caption=caption, use_container_width=True)
        return True


# --------------------------------------------------------------------------- #
# Small helpers                                                                #
# --------------------------------------------------------------------------- #
def _num(x, nd=0):
    try:
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def _date(x):
    try:
        return pd.Timestamp(x).strftime("%d %b %Y")
    except Exception:
        return "–"


def _df(d, height=None, pct_cols=()):
    """A results table: floats rounded, integers with thousands separators."""
    if d is None or not len(d):
        st.caption("Not in this profile.")
        return
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            if (d[c].dropna() % 1 == 0).all() and not any(k in c for k in ("%", "share", "per ", "mean", "median")):
                d[c] = d[c].astype("Int64")
            else:
                d[c] = d[c].round(2)
    kw = {"use_container_width": True, "hide_index": True}
    if height:
        kw["height"] = height
    st.dataframe(d, **kw)


def _metrics(pairs, per_row=4):
    for i in range(0, len(pairs), per_row):
        cols = st.columns(per_row)
        for c, (k, v) in zip(cols, pairs[i:i + per_row]):
            c.metric(k, v)


def _layout(fig, title, ytitle, log_y=False, height=420):
    fig.update_layout(title=dict(text=title, font=dict(size=13), x=0.01, xanchor="left"), height=height, paper_bgcolor=TH["bg"],
                      plot_bgcolor=TH["bg"], font=FONT, margin=dict(l=60, r=20, t=50, b=90),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
                      bargap=0.25)
    fig.update_xaxes(showgrid=False, color=TH["fg"])
    fig.update_yaxes(title=ytitle, gridcolor=TH["grid"], color=TH["fg"], type="log" if log_y else "linear",
                     dtick=1 if log_y else None)
    return fig


def _bar_counts(labels, counts, title, color, log_y, extra=None):
    """Bars with the count written on each bar (hover: count, % of flows and any extra columns)."""
    counts = pd.to_numeric(pd.Series(counts), errors="coerce").fillna(0)
    tot = max(1.0, float(counts.sum()))
    hover = [f"<b>{l}</b><br>{int(v):,} flows ({100 * v / tot:.1f}%)" + (extra[i] if extra else "")
             for i, (l, v) in enumerate(zip(labels, counts))]
    y = counts.where(counts > 0) if log_y else counts       # log axis: no bar for 0
    fig = go.Figure(go.Bar(x=list(labels), y=y, marker_color=color, text=[f"{int(v):,}" for v in counts],
                           textposition="outside", cliponaxis=False, hovertext=hover, hoverinfo="text"))
    return _layout(fig, title, "flows" + (" (log)" if log_y else ""), log_y)


# --------------------------------------------------------------------------- #
# Sections                                                                     #
# --------------------------------------------------------------------------- #
def overview(P):
    S = P.summary
    st.subheader("Data files")
    _df(P.table("inventory"))
    pairs = []
    for tag, lab in FLOW_FILES.items():
        f = S.get(tag)
        if f:
            pairs += [(f"{lab}: flows", _num(f.get("flows"))), (f"{lab}: rows", _num(f.get("rows")))]
    f = S.get("flows5") or S.get("flows60") or {}
    if f:
        pairs += [("Routers (flow data)", _num(f.get("routers"))), ("Device makers (OUIs)", _num(f.get("ouis"))),
                  ("Packets (flow data)", _num(f.get("packets"))),
                  ("Flows on port 443", f"{100 * f.get('share_443_flows', 0):.1f}%"),
                  ("First bin (UTC)", _date(f.get("first"))), ("Last bin (UTC)", _date(f.get("last")))]
    pk = S.get("packets")
    if pk:
        pairs += [("Packet store: routers", _num(pk.get("routers"))), ("Packet store: packets", _num(pk.get("packets"))),
                  ("Packet store: connections", _num(pk.get("connections"))),
                  ("Log files converted", _num(pk.get("log_files")))]
    pl = S.get("pipeline_log")
    if pl:
        pairs += [("Orphan packets (pipeline log)", _num(pl.get("orphan_packets"))),
                  ("Bad lines (pipeline log)", _num(pl.get("bad_lines")))]
    if pairs:
        st.subheader("At a glance")
        _metrics(pairs)
    notes = []
    for tag, lab in FLOW_FILES.items():
        f = S.get(tag) or {}
        if f and f.get("rows", 0) < f.get("rows_in_file", 0):
            notes.append(f"{lab}: only the first {_num(f['rows'])} of {_num(f['rows_in_file'])} rows were profiled "
                         f"(quick look).")
        if f.get("routers_not_contiguous"):
            notes.append(f"{lab}: {f['routers_not_contiguous']} router(s) appear in several places of the file; "
                         f"their flows split across places are counted twice.")
    if pk and pk.get("state_parquet_mismatch"):
        notes.append(f"Packet store: {pk['state_parquet_mismatch']} router(s) have a different packet count in their "
                     f"bookkeeping than in their packet files.")
    for n in notes:
        st.warning(n)


def flow_lengths(P, tag, log_y):
    S = P.summary.get(tag, {})
    bmin = S.get("bin_s", 300) / 60.0
    st.markdown(f"**Number of flows per duration interval.** Duration = number of {bmin:g}-minute bins from the "
                f"flow's first to its last bin × {bmin:g} min (the definition the KL runs use), so the shortest flow "
                f"lasts {bmin:g} min. Lower edge included, upper edge excluded.")
    t = P.table(f"{tag}_flows_per_duration")
    if t is not None and len(t):
        extra = [f"<br>cumulative {r['cumulative % flows']:.1f}% · {r['% packets']:.1f}% of packets"
                 if "cumulative % flows" in t.columns else "" for _, r in t.iterrows()]
        show_scroll(_bar_counts(t["duration"], t["flows"], "Flows per duration interval", TH["normal"], log_y, extra))
        _df(t)
    else:
        st.caption("This profile has no duration-interval table (made with an older version of the profiling "
                   "script); run it again.")
    st.markdown("**Length groups** (edges 30 / 120 / 480 / 1440 min, as `--length-groups` in the KL runs).")
    g = P.table(f"{tag}_length_groups")
    if g is not None and len(g):
        show_scroll(_bar_counts(g["length group"], g["flows"], "Flows per length group", TH["kl"], log_y))
        _df(g)
    m = P.table(f"{tag}_min_bins")
    if m is not None:
        st.markdown("**Flows passing the usual `--min-bins` filters** (before `--min-packets`).")
        _df(m)
    P.img(f"{tag}_durations")
    P.img(f"{tag}_flow_sizes", "A low active share means the flow is mostly silent bins (zeros after padding).")
    c1, _c2 = st.columns(2)
    with c1:
        P.img(f"{tag}_pk_vs_dur")


def lengths_by_bin(P, tag, log_y):
    S = P.summary.get(tag, {})
    bmin = S.get("bin_s", 300) / 60.0
    t = P.table(f"{tag}_flows_per_duration_by_bin")
    if t is None or not len(t):
        st.info("This profile has no bin-size tables (made with an older version of the profiling script); run it "
                "again.")
        return
    st.markdown(f"**The same flows if the data had been binned at other bin sizes.** Computed exactly from this file's "
                f"{bmin:g}-minute bins: at bin size B a flow lasts (number of B-minute bins it touches) × B, so the "
                f"same flow gets longer with coarser bins and moves to a later interval. Bin sizes smaller than the "
                f"file's own bin cannot be derived (use the 1-minute file for them).")
    bins = [c for c in t.columns if c != "duration"]
    pick = st.multiselect("Bin sizes", bins, default=bins, key=f"dp_bins_{tag}")
    if not pick:
        st.caption("Pick at least one bin size.")
        return
    pal = [TH["normal"], TH["kl"], "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", TH["kde"]]
    fig = go.Figure()
    for i, c in enumerate(bins):
        if c not in pick:
            continue
        v = pd.to_numeric(t[c], errors="coerce").fillna(0)
        fig.add_bar(x=t["duration"], y=v.where(v > 0) if log_y else v, name=c, marker_color=pal[i % len(pal)],
                    hovertemplate="%{x}<br>" + c + ": %{y:,} flows<extra></extra>")
    show_scroll(_layout(fig, "Flows per duration interval, by bin size", "flows" + (" (log)" if log_y else ""),
                        log_y, height=460))
    _df(t[["duration"] + pick])
    g = P.table(f"{tag}_length_groups_by_bin")
    if g is not None and len(g):
        fig = go.Figure()
        for i, c in enumerate(bins):
            if c in pick and c in g.columns:
                v = pd.to_numeric(g[c], errors="coerce").fillna(0)
                fig.add_bar(x=g["length group"], y=v.where(v > 0) if log_y else v, name=c,
                            marker_color=pal[i % len(pal)], text=[f"{int(x):,}" for x in v],
                            textposition="outside", cliponaxis=False,
                            hovertemplate="%{x}<br>" + c + ": %{y:,} flows<extra></extra>")
        show_scroll(_layout(fig, "Flows per length group (30 / 120 / 480 / 1440 min), by bin size",
                            "flows" + (" (log)" if log_y else ""), log_y, height=440))
        _df(g[["length group"] + [c for c in pick if c in g.columns]])
    m = P.table(f"{tag}_min_bins_by_bin")
    if m is not None:
        st.markdown("**Flows passing `--min-bins N` at each bin size.**")
        _df(m[["filter"] + [c for c in pick if c in m.columns]])


def columns_channels(P, tag):
    st.markdown("**Column quality** — missing = null or NaN; zero share and quantiles over all rows read "
                "(quantiles from a log histogram, about 12% precision).")
    _df(P.table(f"{tag}_column_quality"), height=420)
    P.img(f"{tag}_zero_share", "A zero IAT = fewer than two packets of that direction in the bin; a zero mean size = "
          "no packet of that direction in the bin.")
    P.img(f"{tag}_channels", "Each channel over all rows, non-zero values, log x axis (orange = the channels the KL "
          "runs use).")
    P.img(f"{tag}_correlation", "Channels that move together (|r| near 1) carry the same information.")


def time_coverage(P, tag):
    P.img(f"{tag}_per_day", "Days with few routers or a sudden drop point at collection gaps.")
    P.img(f"{tag}_coverage_heatmap", "Routers (sorted by first day) × day; white = no rows.")
    P.img(f"{tag}_gaps", "A silence can be a collection gap or a router with no traffic; the Packet store tab shows "
          "the gaps between log files, which are collection gaps.")
    g = P.table(f"{tag}_global_gaps")
    if g is not None:
        st.markdown("**Hours with no data from any router**, longest first.")
        _df(g)
    P.img(f"{tag}_weekhour")


def routers(P, tag):
    r = P.table(f"{tag}_per_router")
    if r is not None:
        st.markdown(f"**Per router**, most flows first ({len(r):,} routers).")
        _df(r, height=420)
    P.img(f"{tag}_routers")


def device_makers(P, tag):
    o = P.table(f"{tag}_per_oui")
    if o is not None:
        st.markdown(f"**Per device maker (OUI)**, most flows first ({len(o):,} OUIs). *randomized MAC* = a "
                    f"locally administered address, not a stable device type.")
        _df(o, height=420)
    P.img(f"{tag}_ouis")
    P.img(f"{tag}_oui_compare", "Per-OUI comparison on a uniform random sample of flows (boxes = quartiles).")
    P.img(f"{tag}_oui_length_groups", "Length-group mix of each OUI's flows.")


def protocols_ports(P, tag):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Protocols**")
        _df(P.table(f"{tag}_protocols"))
    with c2:
        st.markdown("**Connection direction, IoT and ECH flags**")
        _df(P.table(f"{tag}_flags"))
    P.img(f"{tag}_ports", "Port 443 = HTTPS (TCP) and QUIC (UDP).")
    d = P.table(f"{tag}_dst_ports")
    if d is not None:
        st.markdown("**Destination ports**, most flows first.")
        _df(d, height=360)


def no_web(P, tag, log_y):
    """The main flow counts without the HTTP / QUIC flows (src or dst port 80 / 443 by default)."""
    nw = P.summary.get(tag, {}).get("no_web")
    t = P.table(f"{tag}_no_web_summary")
    if not nw or t is None:
        st.info("This profile has no 'without HTTP / QUIC' tables (made with an older version of the profiling "
                "script); run it again.")
        return
    ports = ", ".join(str(p) for p in nw.get("ports", []))
    st.markdown(f"**The same data without the HTTP / QUIC flows**: flows whose source or destination port is {ports} "
                f"(HTTP, HTTPS over TCP and QUIC over UDP) are left out. The KL runs drop the same flows with "
                f"`--exclude-ports`.")
    _metrics([("Flows without HTTP / QUIC", _num(nw.get("flows"))),
              ("Share of all flows", f"{100 * nw.get('share_flows', 0):.1f}%"),
              ("Share of all packets", f"{100 * (nw.get('share_packets') or 0):.1f}%"),
              ("Routers · OUIs left", f"{_num(nw.get('routers'))} · {_num(nw.get('ouis'))}")])
    _df(t.rename(columns={t.columns[0]: "measure"}))
    g = P.table(f"{tag}_no_web_length_groups")
    if g is not None and len(g):
        st.markdown("**Length groups** (30 / 120 / 480 / 1440 min), all flows vs. without HTTP / QUIC.")
        fig = go.Figure()
        for col, name, color in (("flows (all)", "all flows", TH["muted"]),
                                 ("flows without HTTP / QUIC", "without HTTP / QUIC", TH["normal"])):
            v = pd.to_numeric(g[col], errors="coerce").fillna(0)
            fig.add_bar(x=g["length group"], y=v.where(v > 0) if log_y else v, name=name, marker_color=color,
                        text=[f"{int(x):,}" for x in v], textposition="outside", cliponaxis=False,
                        hovertemplate="%{x}<br>" + name + ": %{y:,} flows<extra></extra>")
        show_scroll(_layout(fig, "Flows per length group", "flows" + (" (log)" if log_y else ""), log_y))
        _df(g)
    d = P.table(f"{tag}_no_web_flows_per_duration")
    if d is not None and len(d):
        st.markdown("**Number of flows per duration interval** without HTTP / QUIC (lower edge included, upper edge "
                    "excluded).")
        extra = [f"<br>{r['% kept']:.1f}% of the interval's flows kept" for _, r in d.iterrows()]
        show_scroll(_bar_counts(d["duration"], d["flows without HTTP / QUIC"],
                                "Flows per duration interval, without HTTP / QUIC", TH["normal"], log_y, extra))
        _df(d)
    b = P.table(f"{tag}_no_web_length_groups_by_bin")
    if b is not None and len(b):
        st.markdown("**Flows per length group at other bin sizes**, without HTTP / QUIC.")
        _df(b)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**The flows left out**, by protocol and port (UDP 443 = QUIC)")
        _df(P.table(f"{tag}_web_removed"))
    with c2:
        st.markdown("**Protocols** without HTTP / QUIC")
        _df(P.table(f"{tag}_no_web_protocols"))
    o = P.table(f"{tag}_no_web_per_oui")
    if o is not None:
        st.markdown(f"**Per device maker (OUI)** without HTTP / QUIC, most flows first ({len(o):,} OUIs).")
        _df(o, height=420)


def flow_tab(P, tag, log_y):
    S = P.summary.get(tag, {})
    _metrics([("Rows", _num(S.get("rows"))), ("Flows", _num(S.get("flows"))), ("Routers", _num(S.get("routers"))),
              ("Device makers (OUIs)", _num(S.get("ouis"))), ("Packets", _num(S.get("packets"))),
              ("Flows on port 443", f"{100 * S.get('share_443_flows', 0):.1f}%"),
              ("First bin (UTC)", _date(S.get("first"))), ("Last bin (UTC)", _date(S.get("last")))])
    sec = st.radio("Section", FLOW_SECTIONS, horizontal=True, key=f"dp_sec_{tag}", label_visibility="collapsed")
    st.divider()
    if sec == "Flow lengths":
        flow_lengths(P, tag, log_y)
    elif sec == "Lengths by bin size":
        lengths_by_bin(P, tag, log_y)
    elif sec == "Columns & channels":
        columns_channels(P, tag)
    elif sec == "Time coverage":
        time_coverage(P, tag)
    elif sec == "Routers":
        routers(P, tag)
    elif sec == "Device makers":
        device_makers(P, tag)
    elif sec == "Without HTTP / QUIC":
        no_web(P, tag, log_y)
    else:
        protocols_ports(P, tag)


def series_windows(P):
    S = P.summary
    s, w = S.get("oui_series"), S.get("oui_windows")
    if not s and not w:
        st.caption("Not in this profile.")
        return
    if s:
        st.subheader("Device-maker series")
        _metrics([("Series (router × OUI × direction)", _num(s.get("series"))), ("Routers", _num(s.get("routers"))),
                  ("OUIs", _num(s.get("ouis")))], per_row=3)
        P.img("series_lengths", "Short or mostly silent series give windows that are mostly zeros.")
        _df(P.table("series_per_oui"), height=320)
        _df(P.table("series_per_direction"))
    if w:
        st.subheader("Device-maker windows")
        _metrics([("Windows", _num(w.get("windows"))), ("Bins per window", _num(w.get("window_bins"))),
                  ("Empty windows", f"{100 * w.get('empty_share', 0):.1f}%")], per_row=3)
        P.img("windows_active")
        _df(P.table("windows_per_oui"), height=320)


def packets(P):
    S = P.summary.get("packets")
    if not S:
        st.caption("Not in this profile.")
        return
    _metrics([("Routers", _num(S.get("routers"))), ("Packets", _num(S.get("packets"))),
              ("Connections", _num(S.get("connections"))), ("Log files converted", _num(S.get("log_files"))),
              ("Disk", f"{S.get('disk_bytes', 0) / 2**30:,.1f} GB"),
              ("Bookkeeping ≠ packet files", _num(S.get("state_parquet_mismatch")))])
    P.img("packets_files_per_day", "Drops in files or routers per day = collection gaps.")
    P.img("packets_file_intervals")
    P.img("packets_routers")
    P.img("packets_sample", "From a random sample of routers.")
    t = P.table("packets_per_router")
    if t is not None:
        st.markdown(f"**Per router**, most packets first ({len(t):,} routers).")
        _df(t, height=420)
    pl = P.summary.get("pipeline_log")
    if pl:
        st.markdown(f"**Orphan packets and bad lines** (from the pipeline log): {_num(pl.get('orphan_packets'))} "
                    f"orphan packets, {_num(pl.get('bad_lines'))} bad lines in {_num(pl.get('runs'))} conversion runs.")


# --------------------------------------------------------------------------- #
def page_data_profile():
    st.header("④ Data — what the analyses read")
    page_help("data")
    profs = list_profiles(_profiles_key())
    if not profs:
        st.info(NO_PROFILE_MSG)
        return
    labels = [lab for _, lab in profs]
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        i = st.selectbox("Profile", range(len(profs)), format_func=lambda k: labels[k] + (" (newest)" if k == 0 else ""),
                         key="dp_profile", help="Profiles made with src/tools/data_profile.py, newest first.")
    P = Profile(profs[i][0])
    with c2:
        log_y = st.toggle("Log scale for counts", value=True, key="dp_log",
                          help="Log axis so the rare long flows stay visible next to the many short ones.")
    with c3:
        st.download_button("⬇️ Full report (HTML, zip)", data=_report_zip(P.name, P.mt),
                           file_name=f"data_profile_{P.name}.zip", mime="application/zip",
                           use_container_width=True, help="The same profile as a stand-alone HTML report with "
                                                          "every plot and table (CSV).")
    tabs = ["Overview"] + [lab for tag, lab in FLOW_FILES.items() if tag in P.summary] + \
        ["Device-maker series & windows", "Packet store"]
    which = st.radio("Part", tabs, horizontal=True, key="dp_part", label_visibility="collapsed")
    st.divider()
    if which == "Overview":
        overview(P)
    elif which == "Device-maker series & windows":
        series_windows(P)
    elif which == "Packet store":
        packets(P)
    else:
        tag = next(t for t, lab in FLOW_FILES.items() if lab == which)
        flow_tab(P, tag, log_y)


# ==================================================================================================
# The app frame: page setup, sidebar (navigation, documentation, update notice, chart controls) and the dispatch to the selected page; main() runs on every Streamlit rerun
# ==================================================================================================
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
    "④ Data (what the analyses read)": {
        "q": "How much data is there, how good is it, how is it spread?",
        "methods": {
            "Data profile": (page_data_profile, "Volume, quality, time coverage, flow lengths, routers, device "
                                                "makers, protocols and ports of the data files."),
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
    "**④ Data** — the data the analyses read: volume, quality, time coverage and gaps, flow lengths (also at "
    "other bin sizes), routers, device makers, protocols and ports (from the newest data profile).\n\n"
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
    """Global chart controls (apply to every chart); read by the chart helpers in dashboard_base.py through st.session_state."""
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
    st.sidebar.divider()
    page_fn()
