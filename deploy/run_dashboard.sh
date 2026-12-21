#!/bin/sh
# Start the dashboard by hand (the same command the dashboard service runs).
cd /mnt/anomaly_detection/src
ANOMALY_ROOT=/mnt/anomaly_detection exec /root/.venv/bin/streamlit run dashboard.py \
  --server.address=0.0.0.0 --server.port=8080 \
  --server.headless=true --browser.gatherUsageStats=false
