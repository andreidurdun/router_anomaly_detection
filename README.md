# Router traffic anomaly detection

Looks for unusual network traffic in the per-connection logs of home routers, with several
methods (KL, KDE, device-maker windows, forecasting), and shows the results in a Streamlit
dashboard. An hourly pipeline downloads the new logs, rebuilds the data and re-runs the analyses.

## Layout

```
deploy/                         server setup
  anomaly-pipeline.service      systemd: one pipeline run (download → prepare → detect)
  anomaly-pipeline.timer        systemd: starts it every hour at :17
  run_dashboard.sh              start the dashboard by hand
laptop/
  laptop.toml                   settings for the laptop that downloads the logs and pushes them over ssh
src/                            = /mnt/anomaly_detection/src on the server
  dashboard.py                  Streamlit entry point:  streamlit run dashboard.py
  dashboard_base.py             settings (paths, BUILD_TAG, what each page opens on), help texts, colours,
                                chart helpers, cached readers, saved analyses, OUI -> vendor names
  dashboard_pages.py            the pages (① flows: KL, KDE, KL / KDE per device maker · ② windows ·
                                ③ forecasting · ④ data profile) and the app frame (sidebar, navigation)
  dashboard_documentation.pdf   the user guide (Download documentation button)
  pipeline.py                   the whole pipeline (see python pipeline.py --help): download / push,
                                prepare, detect, command line; standard library only at start-up,
                                so the laptop needs just this file + laptop.toml
  pipeline.toml                 pipeline settings on the server
  extractors/                   logs -> data parquets (used by 'prepare')
    packet_store.py                 logs -> packet parquets (data/packets/), so the logs can be deleted
    new_data_feature_extractor.py   per-flow features (5-min and 1-min bins)
    oui_series_extractor.py         router × device maker × direction series
    series_to_windows.py            series -> fixed windows
  methods/                      the detectors (each writes one run folder under results/)
    anomaly_kl.py                         KL (+ its anomaly report) -> results/anomaly_kl/
    kde_anomaly.py                        KDE (+ the KDE density functions) -> results/kde/
                                          --per-oui: KDE per device maker -> results/kde_oui/
    anomaly_kl_oui.py                     KL per device maker -> results/anomaly_kl_oui/
    oui_router_anomaly.py                 device-maker windows -> results/oui_router/
    forecast_sliding_anomaly.py           forecasting         -> results/sliding/
  tools/
    data_profile.py                       data profile (the dashboard's ④ Data page) -> results/profile/
  keepalive.py                  keeps the server from being stopped for inactivity
unused/                         one-off scripts nothing calls any more (kept for reference, not deployed):
                                length_bias_check.py, refactor_sliding_results.py, sweep_report.py,
                                sweep_sigalpha_reg.py, pcap_to_parquet.py
requirements.txt                dashboard packages
requirements-analysis.txt       pipeline / analysis packages (server only)
```

On the server the project folder is `/mnt/anomaly_detection` (`ANOMALY_ROOT`), with `src/`,
`data/parquet/`, `data/packets/`, `results/` and the pipeline's bookkeeping in `.pipeline/`.

## Commands

Server:

```
cd /mnt/anomaly_detection/src
python pipeline.py                     # download + prepare + detect (what the timer runs)
python pipeline.py prepare | detect    # one step;  --only NAME, --force, --dry-run, --list
python pipeline.py delete-logs --dry-run   # list the logs already saved in data/packets; without --dry-run deletes them
deploy/run_dashboard.sh                # or the dashboard service
```

Laptop (Windows), in a folder that holds `pipeline.py` and `laptop.toml`:

```
python pipeline.py fetch --config laptop.toml      # download the new logs + push them to the server
python pipeline.py push --mark-sent --config laptop.toml
```

An analysis can also be run by hand, from the project folder, e.g.
`python src/methods/kde_anomaly.py --csv data/parquet/new_data_aggregated_5min.parquet --bin 5min …`
(the options the pipeline uses are in `pipeline.toml`).

## Updating to 2026-12-28d (fewer files)

Nothing changes in the results, the data files, the dashboard pages, `pipeline.toml` or the commands;
the code was merged into fewer files:

- dashboard: the `dashboard_app/` folder -> `dashboard_base.py` + `dashboard_pages.py` (next to `dashboard.py`)
- pipeline: the `anomaly_pipeline/` folder -> `pipeline.py`
- `methods/anomaly_report.py` -> `methods/anomaly_kl.py`; `methods/kde_density.py` -> `methods/kde_anomaly.py`
  (its standalone command, scoring a saved .npz, was not used and is gone; the functions are unchanged);
  `methods/anomaly_kl_mac.py` (up to 2026-12-28b) -> `methods/anomaly_kl_oui.py`
- not used by anything, moved to `unused/` (not deployed): `tools/length_bias_check.py`,
  `tools/refactor_sliding_results.py`, `tools/sweep_report.py`, `tools/sweep_sigalpha_reg.py`,
  `extractors/pcap_to_parquet.py`

Server (works whether 2026-12-28c was installed or not), only when no pipeline command is running
(`pgrep -af pipeline.py` prints nothing):

```
systemctl stop anomaly-pipeline.timer
cp -a /mnt/anomaly_detection/src /mnt/anomaly_detection/src.bak-2026-12-28
cd /mnt/anomaly_detection/src
cp <new>/src/{dashboard.py,dashboard_base.py,dashboard_pages.py,pipeline.py} .
cp <new>/src/methods/*.py methods/
cp <new>/src/tools/data_profile.py tools/
rm -rf dashboard_app anomaly_pipeline
rm -f methods/anomaly_report.py methods/kde_density.py methods/anomaly_kl_mac.py extractors/pcap_to_parquet.py \
      tools/length_bias_check.py tools/refactor_sliding_results.py tools/sweep_report.py tools/sweep_sigalpha_reg.py
systemctl restart anomaly-dashboard.service
systemctl start anomaly-pipeline.timer
```

Do not copy `extractors/` (unchanged; a new file date makes the next `prepare` re-extract every
router) or `pipeline.toml` (unchanged). `methods/case_files.py`, if you have it, stays.

Laptop: replace `pipeline.py` and delete the `anomaly_pipeline/` folder next to it.
