"""Showing charts: the Zoom frame, global Normalize X / Y, the modebar, score distributions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from .theme import FONT, MODEBAR, TH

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
