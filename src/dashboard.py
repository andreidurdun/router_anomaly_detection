#!/usr/bin/env python3
"""
dashboard.py — Streamlit dashboard of the network-traffic anomaly results.

    streamlit run dashboard.py

Reads <project>/results/ and <project>/data/parquet/ ($ANOMALY_ROOT, default /mnt/anomaly_detection).
The code is in two files next to this one (deploy the three together, with dashboard_documentation.pdf):

    dashboard_base.py   settings (paths, BUILD_TAG, what each page opens on), help texts and colour
                        legends, light / dark plot colours, chart helpers (Zoom frame, Normalize X / Y,
                        score distributions), cached data readers, saved analyses (readable names +
                        the run picker), OUI -> vendor name (netaddr + optional overrides CSV)
    dashboard_pages.py  the pages: ① flows (KL, KDE, KL / KDE per device maker) · ② device-maker
                        traffic (windows) · ③ forecasting · ④ data profile; and the app frame
                        (page setup, sidebar, navigation)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dashboard_pages import main  # noqa: E402

main()
