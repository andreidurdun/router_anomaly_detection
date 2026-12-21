"""① Connections (flows): KL per device maker (OUI) — results/anomaly_kl_oui/<run>/split*/scores_all.csv.
Same layout as the KL / KDE pages (shared helpers in views/flows.py)."""
import os

import pandas as pd
import streamlit as st

from ..data import as_bool, config_channels, map_unique, read_config, resolve_flow_parquet, resolve_parquet, split_load_scores
from ..help_texts import color_legend, page_help
from ..runs import pick_run
from ..settings import DATA_DIR, DEF_FLOW_PARQUET, DEF_SPLIT_RUNS, DEFAULT_PICK, NO_RUN_MSG
from ..vendors import oui_label
from .flows import flow_anomaly_table, flow_compare_section, flow_page_metrics, flow_pick_labels, prep_flow_df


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
