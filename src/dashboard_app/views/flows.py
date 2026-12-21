"""① Connections (flows): the KL and KDE pages, and the comparison block shared with KL-OUI."""
import math
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..charts import fmt_dur, fragment, pretty, render_score_distribution, show, show_scroll, sync_x
from ..data import (as_bool, config_channels, fast_read_csv, flag_mask, flow_meta_map, get_flow_frames, map_unique,
                    read_config, read_csv_cached, resolve_flow_parquet, resolve_parquet)
from ..help_texts import REGION_HELP, color_legend, flow_features_help, page_help
from ..runs import pick_run, run_rule_default
from ..settings import DEF_KDE_OUI_RUNS, DATA_DIR, DEF_KDE_RUNS, DEF_KL_RUNS, DEFAULT_N_NORMALS, DEFAULT_PICK, NO_RUN_MSG
from ..theme import FONT, TH
from ..vendors import add_vendor_col, oui_label, oui_vendor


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
