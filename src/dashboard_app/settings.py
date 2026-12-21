"""Fixed settings of the dashboard: where the data and results are, and what each page opens on.

The project folder is fixed on the server and never shown or editable in the app; override it
with $ANOMALY_ROOT (no code edit needed).
"""
import os

BUILD_TAG = "2026-12-21b"   # bump each delivery so you can confirm the running app is the new code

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
DOC_PDF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard_documentation.pdf")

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
# runs.run_label); RUN_LABELS only overrides it. Each page opens on DEFAULT_RUN if set, else on the run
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
