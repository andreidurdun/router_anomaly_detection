#!/usr/bin/env python3
"""
dashboard.py — Streamlit dashboard of the network-traffic anomaly results.

    streamlit run dashboard.py

Reads <project>/results/ and <project>/data/parquet/ ($ANOMALY_ROOT, default /mnt/anomaly_detection).
The code is in the dashboard_app/ folder next to this file (deploy both together):

    app.py         page setup, sidebar (navigation, documentation, update notice, chart controls)
    settings.py    paths, BUILD_TAG, what each page opens on
    theme.py       light / dark plot colours
    charts.py      Zoom frame, Normalize X / Y, score distributions
    data.py        cached readers for results files and the flow parquets
    runs.py        saved analyses: readable names + the run picker
    vendors.py     OUI -> vendor name (netaddr + optional overrides CSV)
    help_texts.py  "How to read this page" texts and colour legends
    views/         one module per page family:
                     flows.py (KL, KDE) · kl_oui.py (KL per device maker) ·
                     windows.py (device-maker traffic) · forecasting.py (sliding-window forecast)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dashboard_app.app import main  # noqa: E402

main()
