#!/usr/bin/env python3
"""
pipeline.py — downloads the new router logs and re-runs the anomaly-detection analyses.

The code lives in the anomaly_pipeline/ folder next to this file (copy both together, also to
the laptop). Run `python pipeline.py --help` for every command; the settings are in pipeline.toml
(server) or laptop.toml (laptop).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from anomaly_pipeline.cli import main  # noqa: E402

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
