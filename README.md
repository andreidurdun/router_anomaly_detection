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
  dashboard_app/                the dashboard code
    app.py                      page setup, sidebar, navigation
    settings.py                 paths, BUILD_TAG, what each page opens on
    theme.py, charts.py         colours, Zoom frame, Normalize X / Y, score distributions
    data.py, runs.py            cached readers, saved analyses and their readable names
    vendors.py, help_texts.py   OUI -> vendor names, page help texts
    views/                      flows.py (KL, KDE) · kl_oui.py · windows.py · forecasting.py
  dashboard_documentation.pdf   the user guide (Download documentation button)
  pipeline.py                   pipeline entry point (see python pipeline.py --help)
  pipeline.toml                 pipeline settings on the server
  anomaly_pipeline/             the pipeline code
    config.py                   reads pipeline.toml / laptop.toml
    download.py                 1. download new / grown logs from the log server
    push.py                     send the logs to the server over ssh (laptop)
    prepare.py                  2. convert closed logs to packet parquets, rebuild the data parquets
    detect.py                   3. run the analyses that are due, keep the newest runs
    cli.py, common.py           command line, lock, logging, dashboard stamp
  extractors/                   logs -> data parquets
    packet_store.py                 logs -> packet parquets (data/packets/), so the logs can be deleted
    new_data_feature_extractor.py   per-flow features (5-min and 1-min bins)
    oui_series_extractor.py         router × device maker × direction series
    series_to_windows.py            series -> fixed windows
    pcap_to_parquet.py              pcap captures -> parquet (older data source)
  methods/                      the detectors (each writes one run folder under results/)
    anomaly_kl.py (+ anomaly_report.py)   KL                  -> results/anomaly_kl/
    kde_anomaly.py (+ kde_density.py)     KDE                 -> results/kde/
                                          --per-oui: KDE per device maker -> results/kde_oui/
    anomaly_kl_oui.py (+ anomaly_kl_mac.py) KL per device maker -> results/anomaly_kl_oui/
    oui_router_anomaly.py                 device-maker windows -> results/oui_router/
    forecast_sliding_anomaly.py           forecasting         -> results/sliding/
  tools/                        one-off checks and experiments (not used by the pipeline)
    length_bias_check.py, refactor_sliding_results.py, sweep_sigalpha_reg.py, sweep_report.py
  keepalive.py                  keeps the server from being stopped for inactivity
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

Laptop (Windows), in a folder that holds `pipeline.py`, `anomaly_pipeline/` and `laptop.toml`:

```
python pipeline.py fetch --config laptop.toml      # download the new logs + push them to the server
python pipeline.py push --mark-sent --config laptop.toml
```

An analysis can also be run by hand, from the project folder, e.g.
`python src/methods/kde_anomaly.py --csv data/parquet/new_data_aggregated_5min.parquet --bin 5min …`
(the options the pipeline uses are in `pipeline.toml`).

## Moving from the old flat `src/` folder

Nothing changes in the results, the data files, the dashboard or the commands; only where the
files are. Older `pipeline.toml` files keep working: a bare `script = "anomaly_kl.py"` is looked
up in `methods/`, `extractors/` and `tools/`.

Server:

1. Stop the timer and back up the code:
   `systemctl stop anomaly-pipeline.timer` and `cp -a /mnt/anomaly_detection/src /mnt/anomaly_detection/src.bak`
2. Copy the new `src/` over `/mnt/anomaly_detection/src/` (adds `dashboard_app/`,
   `anomaly_pipeline/`, `extractors/`, `methods/`, `tools/`; replaces `dashboard.py`, `pipeline.py`,
   `pipeline.toml`, `keepalive.py`, `dashboard_documentation.pdf`).
3. If you changed `pipeline.toml` on the server since the last delivery, keep your copy instead (it still works).
4. Move any project script that is not in this repository but is imported by one that is:
   `case_files.py` -> `src/methods/` (optional in `anomaly_report.py`; without it the case
   files are skipped, as before when it was missing), `oui_cluster_experiment.py` -> `src/tools/`.
5. Delete the old copies from `src/`: `anomaly_kl.py anomaly_kl_mac.py anomaly_kl_oui.py anomaly_report.py
   kde_anomaly.py kde_density.py oui_router_anomaly.py forecast_sliding_anomaly.py
   new_data_feature_extractor.py oui_series_extractor.py series_to_windows.py pcap_to_parquet.py
   length_bias_check.py sweep_report.py sweep_sigalpha_reg.py t.py`, plus the empty files `0`,
   `th[mae_k]`, `th[mape_k]`, `th[mape_min]` if they are there.
6. Restart the dashboard (its service, or `deploy/run_dashboard.sh`) and start the timer again:
   `systemctl start anomaly-pipeline.timer`. The systemd files are unchanged; no reinstall needed.
7. The first `prepare` after the move re-extracts every router once (the extractors moved, which
   the per-router cache treats as new code); after that it is incremental again.

Laptop: put `pipeline.py` **and the `anomaly_pipeline/` folder** (both from `src/`) next to
`laptop.toml`. The command and the scheduled task stay the same.
