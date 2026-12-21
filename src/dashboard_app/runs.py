"""Saved analyses ("runs"): listing, readable names, and the run picker in the sidebar."""
import glob
import os
import re

import pandas as pd
import streamlit as st

from .data import as_bool, map_unique, read_config, read_csv_cached, split_load_scores
from .settings import DEFAULT_PICK, DEFAULT_RUN, RUN_DEFAULTS, RUN_LABELS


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

