"""① Connections (flows): KL per device maker (OUI) — results/anomaly_kl_oui/<run>/split*/scores_all.csv.
Same layout as the KL / KDE pages (shared helpers in views/flows.py)."""
import os

import pandas as pd
import streamlit as st

from ..data import as_bool, map_unique, resolve_parquet, split_load_scores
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
